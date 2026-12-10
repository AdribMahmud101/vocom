package com.vocom

import android.net.LocalSocket
import android.net.LocalSocketAddress
import android.system.Os
import android.system.OsConstants
import android.system.StructTimeval
import java.io.DataInputStream
import java.io.DataOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Persistent Unix-socket client for vocom-tse (VoxLock causal target speaker
 * extraction). Non-throwing: any failure closes the socket and lets LoopAndroid
 * fall back cleanly to raw mic frames.
 */
internal class TseClient(
    private val socketPath: String = "/data/local/tmp/stream-asr/tse.sock"
) {
    private var socket: LocalSocket? = null
    private var input: DataInputStream? = null
    private var output: DataOutputStream? = null

    @Volatile var lastError: String = "none"
        private set

    @Synchronized
    fun connectOnce(): Boolean {
        if (socket != null) return true
        return try {
            val s = LocalSocket()
            s.connect(LocalSocketAddress(socketPath, LocalSocketAddress.Namespace.FILESYSTEM))
            val timeout = StructTimeval.fromMillis(IO_TIMEOUT_MS)
            Os.setsockoptTimeval(s.fileDescriptor, OsConstants.SOL_SOCKET, OsConstants.SO_RCVTIMEO, timeout)
            Os.setsockoptTimeval(s.fileDescriptor, OsConstants.SOL_SOCKET, OsConstants.SO_SNDTIMEO, timeout)
            socket = s
            input = DataInputStream(s.inputStream)
            output = DataOutputStream(s.outputStream)
            lastError = "none"
            true
        } catch (t: Throwable) {
            lastError = "${t.javaClass.simpleName}: ${t.message}"
            close()
            false
        }
    }

    @Synchronized
    fun processBatch(pcm44k: ByteArray): ShortArray? {
        val out = output ?: return null
        val inp = input ?: return null
        return try {
            out.writeInt(pcm44k.size)
            out.write(pcm44k)
            out.flush()
            val outLen = inp.readInt()
            if (outLen < 0 || outLen > MAX_OUT_BYTES || outLen % 2 != 0) {
                lastError = "invalid TSE reply length=$outLen"
                close()
                return null
            }
            if (outLen == 0) return ShortArray(0)
            val bytes = ByteArray(outLen)
            inp.readFully(bytes)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val shorts = ShortArray(outLen / 2)
            for (i in shorts.indices) shorts[i] = bb.getShort(i * 2)
            shorts
        } catch (t: Throwable) {
            lastError = "${t.javaClass.simpleName}: ${t.message}"
            close()
            null
        }
    }

    @Synchronized
    fun close() {
        try { socket?.close() } catch (_: Throwable) {}
        socket = null
        input = null
        output = null
    }

    companion object {
        private const val IO_TIMEOUT_MS = 250L
        private const val MAX_OUT_BYTES = 131072
    }
}
