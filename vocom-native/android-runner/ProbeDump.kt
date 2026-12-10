package com.vocom

import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.SystemClock
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.sqrt
import kotlin.system.exitProcess

/**
 * Echo-residual measurement probe (Kotlin, headless, root via su).
 * Stable entry class: com.vocom.ProbeDump
 *
 * Mirrors probes/HeadlessVoiceAec.kt: VOICE_COMMUNICATION capture with AEC+NS
 * attached and explicitly enabled, 44.1 kHz mono 16-bit, 20 ms frames, and a
 * STREAM_MUSIC AudioTrack replaying the TTS WAV in a loop.
 */
object ProbeDump {
    private const val RATE = 44100
    private const val IN_CHANNELS = AudioFormat.CHANNEL_IN_MONO
    private const val OUT_CHANNELS = AudioFormat.CHANNEL_OUT_MONO
    private const val ENCODING = AudioFormat.ENCODING_PCM_16BIT
    private const val FRAME_SAMPLES = 882             // 20 ms @ 44.1 kHz
    private const val FRAME_BYTES = FRAME_SAMPLES * 2
    private const val REC_BUF_BYTES = 7056            // proven contract
    private const val FRAMES_PER_LINE = 1000 / 20      // 50 frames = 1 s
    private const val WAV_PATH = "/data/local/tmp/vocom-edge-tts/test.wav"
    private const val OUT_DIR = "/data/local/tmp/vocom-edge"
    private const val AMBIENT_MS = 3000
    private const val LOOPBACK_MS = 10000
    private val THRESHOLDS = doubleArrayOf(0.045, 0.08, 0.12)

    private class PhaseStats(val name: String) {
        val rms = ArrayList<Double>(600)
        var frames = 0

        fun add(v: Double) {
            rms.add(v)
            frames++
        }
    }

    private class Player(
        private val track: AudioTrack,
        private val pcm: ByteArray,
        private val endMs: Long
    ) : Thread() {
        @Volatile
        var stop = false

        @Volatile
        var loops = 0

        init {
            isDaemon = true
        }

        override fun run() {
            val durMs = pcm.size * 1000L / (2L * RATE)
            while (!stop && SystemClock.elapsedRealtime() < endMs) {
                val written = track.write(pcm, 0, pcm.size)
                if (written < 0) {
                    println("PLAYER write error=$written")
                    break
                }
                if (written != pcm.size) {
                    println("PLAYER short write=$written/${pcm.size}")
                }
                loops++
                try {
                    sleep(durMs)
                } catch (e: InterruptedException) {
                    break
                }
            }
            println("PLAYER loops=$loops fileDurMs=$durMs pcmBytes=${pcm.size}")
        }
    }

    @JvmStatic
    fun main(args: Array<String>) {
        println("=== ECHO RESIDUAL PROBE: com.vocom.ProbeDump (Kotlin) ===")
        println("device=headless runtime=app_process(root) source=VOICE_COMMUNICATION " +
                "effects=AEC+NS rate=$RATE frameMs=20")
        setMusicVolumeMax()

        val loopPcm = try {
            val data = readWavPcm(WAV_PATH)
            println("WAV path=$WAV_PATH pcmBytes=${data.size} " +
                    "durationMs=${data.size * 1000L / (2L * RATE)}")
            data
        } catch (t: Throwable) {
            println("FATAL cannot read WAV: $t")
            println("=== END PROBE ===")
            exitProcess(0)
        }

        try {
            File(OUT_DIR).mkdirs()
        } catch (t: Throwable) {
            println("WARN cannot create OUT_DIR=$OUT_DIR: $t")
        }

        val ambient = PhaseStats("ambient")
        val loopback = PhaseStats("loopback")

        try {
            println("--- PHASE ambient (${AMBIENT_MS} ms, no playback, AEC+NS attached) ---")
            capture(AMBIENT_MS, null, ambient)
        } catch (t: Throwable) {
            println("FATAL ambient: $t")
        }

        try {
            println("--- PHASE loopback (${LOOPBACK_MS} ms, repeated WAV playback, AEC+NS attached) ---")
            capture(LOOPBACK_MS, loopPcm, loopback)
        } catch (t: Throwable) {
            println("FATAL loopback: $t")
        }

        printStats(ambient)
        printStats(loopback)
        println("=== END PROBE ===")
        exitProcess(0) // ART keeps non-daemon audio threads alive; force clean exit
    }

    private fun setMusicVolumeMax() {
        try {
            val p = Runtime.getRuntime().exec(
                arrayOf("cmd", "media_session", "volume", "--stream", "3", "--set", "160")
            )
            val rc = p.waitFor()
            println("VOLUME STREAM_MUSIC set=160 rc=$rc")
        } catch (t: Throwable) {
            println("VOLUME STREAM_MUSIC set failed: $t")
        }
    }

    private fun capture(durationMs: Int, loop: ByteArray?, stats: PhaseStats) {
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            RATE, IN_CHANNELS, ENCODING, REC_BUF_BYTES
        )
        check(rec.state == AudioRecord.STATE_INITIALIZED) { "AudioRecord not initialized" }
        val sessionId = rec.audioSessionId
        var aec: AcousticEchoCanceler? = null
        var ns: NoiseSuppressor? = null
        try {
            aec = AcousticEchoCanceler.create(sessionId)
            ns = NoiseSuppressor.create(sessionId)
            // create() returns disabled effects on this device; enable explicitly.
            val aecSet = try { aec?.setEnabled(true) ?: false } catch (t: Throwable) {
                println("WARN aec.setEnabled threw: $t"); false
            }
            val nsSet = try { ns?.setEnabled(true) ?: false } catch (t: Throwable) {
                println("WARN ns.setEnabled threw: $t"); false
            }
            println("EFFECTS phase=${stats.name} sessionId=$sessionId " +
                    "source=VOICE_COMMUNICATION aecCreated=${aec != null} aecSetEnabled=$aecSet " +
                    "aecEnabled=${aec?.enabled == true} aecHasControl=${aec?.hasControl() == true} " +
                    "nsCreated=${ns != null} nsSetEnabled=$nsSet nsEnabled=${ns?.enabled == true} " +
                    "nsHasControl=${ns?.hasControl() == true}")

            rec.startRecording()
            val start = SystemClock.elapsedRealtime()
            val end = start + durationMs
            var track: AudioTrack? = null
            var player: Player? = null
            if (loop != null) {
                val minBuf = AudioTrack.getMinBufferSize(RATE, OUT_CHANNELS, ENCODING)
                val bufSize = maxOf(minBuf, loop.size)
                track = AudioTrack(AudioManager.STREAM_MUSIC, RATE, OUT_CHANNELS, ENCODING,
                        bufSize, AudioTrack.MODE_STREAM)
                check(track.state == AudioTrack.STATE_INITIALIZED) { "AudioTrack not initialized" }
                track.setVolume(1.0f)
                println("PLAYBACK phase=${stats.name} trackBufBytes=$bufSize minBufBytes=$minBuf " +
                        "streamMusicVolume=max(160, set via cmd)")
                player = Player(track, loop, end)
                player.start()
                track.play()
            }

            val captured = ByteArrayOutputStream(durationMs * RATE / 1000 * 2)
            val frame = ByteArray(FRAME_BYTES)
            val line = StringBuilder(300)
            var inLine = 0
            while (SystemClock.elapsedRealtime() < end) {
                val n = rec.read(frame, 0, FRAME_BYTES)
                if (n > 0) {
                    captured.write(frame, 0, n)
                    if (n == FRAME_BYTES) {
                        val rms = rmsOf(frame, n)
                        stats.add(rms)
                        if (inLine > 0) line.append(',')
                        line.append(fmt4(rms))
                        inLine++
                        if (inLine == FRAMES_PER_LINE) {
                            println("RMS ${stats.name} sec=${stats.frames / FRAMES_PER_LINE} $line")
                            line.setLength(0)
                            inLine = 0
                        }
                    }
                } else if (n < 0) {
                    println("WARN AudioRecord.read error=$n")
                    break
                }
            }
            if (inLine > 0) {
                println("RMS ${stats.name} sec=${stats.frames / FRAMES_PER_LINE} $line")
                line.setLength(0)
            }

            val elapsed = SystemClock.elapsedRealtime() - start
            if (player != null && track != null) {
                player.stop = true
                try {
                    player.join(1000)
                } catch (e: InterruptedException) {
                    Thread.currentThread().interrupt()
                }
                track.stop()
                track.release()
            }
            rec.stop()
            val wav = File(OUT_DIR, "probe-${stats.name}.wav")
            saveWav(wav, captured.toByteArray())
            println("CAPTURE phase=${stats.name} elapsedMs=$elapsed bytes=${captured.size()} " +
                    "frames=${stats.frames} wav=${wav.absolutePath}")
        } finally {
            try { aec?.release() } catch (t: Throwable) {}
            try { ns?.release() } catch (t: Throwable) {}
            rec.release()
        }
    }

    private fun saveWav(file: File, pcm: ByteArray) {
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + pcm.size)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1)          // PCM
        header.putShort(1)          // mono
        header.putInt(RATE)
        header.putInt(RATE * 2)     // byte rate
        header.putShort(2)          // block align
        header.putShort(16)         // bits per sample
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(pcm.size)
        FileOutputStream(file).use {
            it.write(header.array())
            it.write(pcm)
        }
    }

    private fun rmsOf(data: ByteArray, len: Int): Double {
        if (len < 2) return 0.0
        var sum = 0.0
        var count = 0
        var i = 0
        while (i + 1 < len) {
            val v = sample(data, i)
            sum += v * v
            count++
            i += 2
        }
        return if (count > 0) sqrt(sum / count) else 0.0
    }

    private fun sample(data: ByteArray, i: Int): Double {
        var v = (data[i].toInt() and 0xff) or ((data[i + 1].toInt() and 0xff) shl 8)
        if (v > 32767) v -= 65536
        return v / 32768.0
    }

    private fun printStats(s: PhaseStats) {
        if (s.frames == 0) {
            println("STATS phase=${s.name} MISSING")
            return
        }
        var sum = 0.0
        var peak = 0.0
        for (v in s.rms) {
            sum += v
            if (v > peak) peak = v
        }
        println("STATS phase=${s.name} frames=${s.frames} avgRms=${fmt6(sum / s.frames)} " +
                "peakRms=${fmt6(peak)}")
        for (th in THRESHOLDS) {
            var count = 0
            var run = 0
            var longest = 0
            for (v in s.rms) {
                if (v > th) {
                    count++
                    run++
                    if (run > longest) longest = run
                } else {
                    run = 0
                }
            }
            println("STATS_THRESH phase=${s.name} threshold=${fmt3(th)} " +
                    "framesAbove=$count longestRun=$longest")
        }
    }

    private fun fmt3(v: Double): String = String.format(Locale.US, "%.3f", v)
    private fun fmt4(v: Double): String = String.format(Locale.US, "%.4f", v)
    private fun fmt6(v: Double): String = String.format(Locale.US, "%.6f", v)

    private fun readWavPcm(path: String): ByteArray {
        val all = FileInputStream(path).use { it.readBytes() }
        check(all.size >= 12 && ascii(all, 0, 4) == "RIFF") { "not a RIFF file" }
        var off = 12
        while (off + 8 <= all.size) {
            val id = ascii(all, off, 4)
            val size = le32(all, off + 4)
            if (id == "data") {
                val len = minOf(size, all.size - off - 8)
                return all.copyOfRange(off + 8, off + 8 + len)
            }
            off += 8 + size + (size and 1)
        }
        error("no data chunk in WAV")
    }

    private fun ascii(b: ByteArray, off: Int, len: Int): String {
        val sb = StringBuilder(len)
        for (i in off until off + len) sb.append(b[i].toInt().toChar())
        return sb.toString()
    }

    private fun le32(b: ByteArray, off: Int): Int =
        (b[off].toInt() and 0xff) or
            ((b[off + 1].toInt() and 0xff) shl 8) or
            ((b[off + 2].toInt() and 0xff) shl 16) or
            ((b[off + 3].toInt() and 0xff) shl 24)
}
