package com.vocom

import android.net.LocalSocket
import android.net.LocalSocketAddress
import android.system.Os
import android.system.OsConstants
import android.system.StructTimeval
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeUnit

/** One utterance. IPC and network waits stay off the capture thread. */
internal class AssemblyStream {
    data class Final(val ticket: String, val transcript: String)

    private val frames = ArrayBlockingQueue<ByteArray>(200)
    private val result = CompletableFuture<Final?>()
    private var sealed = false
    private val batch = ByteArrayOutputStream(CHUNK_BYTES)

    @Volatile var ready: Boolean = false
        private set
    @Volatile var failed: Boolean = false
        private set
    @Volatile var latestPartial: String = ""
        private set
    @Volatile var latestEndpoint: Boolean = false
        private set
    @Volatile private var activeSocket: LocalSocket? = null

    init {
        Thread({ runStream() }, "assemblyai-stream").apply {
            isDaemon = true
            start()
        }
    }

    fun isLive(): Boolean = !failed && !result.isDone

    fun append(pcm: ByteArray) {
        if (failed || result.isDone) return
        var offset = 0
        while (offset < pcm.size) {
            val count = minOf(CHUNK_BYTES - batch.size(), pcm.size - offset)
            batch.write(pcm, offset, count)
            offset += count
            if (batch.size() == CHUNK_BYTES) flush()
            if (failed || result.isDone) return
        }
    }

    // Called by the capture thread before handing the session to the turn worker.
    fun seal() {
        if (sealed || failed || result.isDone) return
        sealed = true
        flush()
        enqueue(ByteArray(0))
    }

    fun cancel() {
        failed = true
        ready = false
        result.complete(null)
        try { activeSocket?.close() } catch (_: Throwable) {}
    }

    fun final(): Final? = try {
        result.get(2600, TimeUnit.MILLISECONDS)
    } catch (_: Exception) {
        cancel()
        println("ASR streaming wait expired; using local ASR")
        null
    }

    private fun flush() {
        if (batch.size() == 0) return
        enqueue(batch.toByteArray())
        batch.reset()
    }

    private fun enqueue(pcm: ByteArray) {
        if (!frames.offer(pcm)) {
            failed = true
            result.complete(null)
        }
    }

    private fun readResponses(socket: LocalSocket) {
        try {
            val reader = socket.inputStream.bufferedReader(Charsets.UTF_8)
            while (!result.isDone) {
                val line = reader.readLine() ?: break
                when {
                    line == "R" -> ready = true
                    line.startsWith("P ") && line.length >= 4 -> {
                        ready = true
                        latestEndpoint = line[2] == '1'
                        latestPartial = line.substring(4)
                    }
                    line.startsWith("F ") -> {
                        val rest = line.substring(2)
                        val sp = rest.indexOf(' ')
                        if (sp > 0) {
                            val ticket = rest.substring(0, sp)
                            val transcript = rest.substring(sp + 1).trim()
                            if (TICKET.matches(ticket) && transcript.isNotEmpty()) {
                                result.complete(Final(ticket, transcript))
                            }
                        }
                        break
                    }
                }
            }
        } catch (_: Exception) {
            // Writer or final() handles fallback when result is incomplete.
        } finally {
            if (!result.isDone) {
                failed = true
                ready = false
                result.complete(null)
            }
        }
    }

    private fun runStream() {
        try {
            LocalSocket().use { socket ->
                activeSocket = socket
                socket.connect(LocalSocketAddress(SOCKET, LocalSocketAddress.Namespace.FILESYSTEM))
                val rcvTimeout = StructTimeval.fromMillis(18_000L)
                val sndTimeout = StructTimeval.fromMillis(3_000L)
                Os.setsockoptTimeval(socket.fileDescriptor, OsConstants.SOL_SOCKET, OsConstants.SO_RCVTIMEO, rcvTimeout)
                Os.setsockoptTimeval(socket.fileDescriptor, OsConstants.SOL_SOCKET, OsConstants.SO_SNDTIMEO, sndTimeout)
                val readerThread = Thread({ readResponses(socket) }, "assemblyai-read").apply {
                    isDaemon = true
                    start()
                }
                val output = DataOutputStream(socket.outputStream)
                while (!failed && !result.isDone) {
                    val pcm = frames.poll(4, TimeUnit.SECONDS) ?: break
                    output.writeInt(pcm.size)
                    if (pcm.isNotEmpty()) output.write(pcm)
                    output.flush()
                    if (pcm.isEmpty()) {
                        try {
                            result.get(2500, TimeUnit.MILLISECONDS)
                        } catch (_: Exception) {
                        }
                        break
                    }
                }
                try { readerThread.join(200) } catch (_: InterruptedException) {}
            }
        } catch (e: Exception) {
            if (!failed) {
                println("ASR streaming unavailable (${e.javaClass.simpleName}); using local ASR")
            }
        } finally {
            activeSocket = null
            if (!result.isDone) {
                failed = true
                ready = false
                result.complete(null)
            }
        }
    }

    companion object {
        private const val SOCKET = "/data/local/tmp/stream-asr/assemblyai.sock"
        private const val CHUNK_BYTES = 8820 // 100 ms at 44.1 kHz mono PCM16.
        private val TICKET = Regex("[0-9a-f]{32}")
    }
}
