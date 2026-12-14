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
import java.io.FileInputStream
import java.util.Locale
import kotlin.math.sqrt
import kotlin.system.exitProcess

/**
 * P1 platform-AEC hardware gate probe (Kotlin, headless, root via su).
 * Stable entry class: com.vocom.HeadlessVoiceAec
 */
object HeadlessVoiceAec {
    private const val RATE = 44100
    private const val IN_CHANNELS = AudioFormat.CHANNEL_IN_MONO
    private const val OUT_CHANNELS = AudioFormat.CHANNEL_OUT_MONO
    private const val ENCODING = AudioFormat.ENCODING_PCM_16BIT
    private const val FRAME_SAMPLES = 882             // 20 ms @ 44.1 kHz
    private const val FRAME_BYTES = FRAME_SAMPLES * 2
    private const val REC_BUF_BYTES = 7056            // proven contract
    private const val WAV_PATH = "/data/local/tmp/vocom-edge-tts/test.wav"
    private const val GATE_MAX_AEC_ON_AVG_RMS = 0.02

    private class Stats {
        var avgRms = 0.0      // mean of 20 ms frame RMS values
        var peakRms = 0.0     // max of 20 ms frame RMS values
        var overallRms = 0.0  // RMS over whole capture (extra diagnostic)
        var frames = 0
        var samples = 0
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
        println("=== P1 PLATFORM-AEC PROBE: com.vocom.HeadlessVoiceAec (Kotlin) ===")
        println("device=OnePlus11/eb3cea7b mode=headless runtime=app_process(root)")

        val aecAvailable = try {
            AcousticEchoCanceler.isAvailable()
        } catch (t: Throwable) {
            println("WARN AcousticEchoCanceler.isAvailable threw: $t")
            false
        }
        val nsAvailable = try {
            NoiseSuppressor.isAvailable()
        } catch (t: Throwable) {
            println("WARN NoiseSuppressor.isAvailable threw: $t")
            false
        }
        println("AVAILABILITY AcousticEchoCanceler.isAvailable()=$aecAvailable")
        println("AVAILABILITY NoiseSuppressor.isAvailable()=$nsAvailable")

        val pcm = try {
            val data = readWavPcm(WAV_PATH)
            println("WAV path=$WAV_PATH pcmBytes=${data.size} durationMs=${data.size * 1000L / (2L * RATE)}")
            data
        } catch (t: Throwable) {
            println("FATAL cannot read WAV: $t")
            printVerdict(false, false, false, null, null)
            return
        }

        var baseline: Stats? = null
        var noAec: Stats? = null
        var aecOn: Stats? = null
        val created = booleanArrayOf(false, false)

        try {
            println("--- PHASE BASELINE (3000 ms ambient, NO playback, NO effects) ---")
            baseline = capture(3000, null, false, null)
            printStats("BASELINE", baseline)
        } catch (t: Throwable) {
            println("FATAL baseline: $t")
        }

        try {
            println("--- PHASE NO_AEC (8000 ms playback loopback, NO effects) ---")
            noAec = capture(8000, pcm, false, null)
            printStats("NO_AEC", noAec)
        } catch (t: Throwable) {
            println("FATAL no-AEC: $t")
        }

        try {
            println("--- PHASE AEC_ON (8000 ms playback loopback, AEC+NS attached) ---")
            aecOn = capture(8000, pcm, true, created)
            printStats("AEC_ON", aecOn)
        } catch (t: Throwable) {
            println("FATAL AEC-on: $t")
        }

        // Diagnostic only: platform AEC is normally tuned for VOICE_COMMUNICATION.
        try {
            println("--- PHASE DIAG_VC_AEC (diagnostic: VOICE_COMMUNICATION source, AEC+NS enabled) ---")
            val diag = capture(8000, pcm, true, booleanArrayOf(false, false),
                    MediaRecorder.AudioSource.VOICE_COMMUNICATION)
            printStats("DIAG_VC_AEC", diag)
        } catch (t: Throwable) {
            println("FATAL diagnostic VOICE_COMMUNICATION: $t")
        }

        printVerdict(aecAvailable, nsAvailable, created[0] && created[1], noAec, aecOn)
        println("=== END PROBE ===")
        exitProcess(0) // ART keeps non-daemon audio threads alive; force clean exit
    }

    private fun printVerdict(
        aecAvailable: Boolean,
        nsAvailable: Boolean,
        effectsCreated: Boolean,
        noAec: Stats?,
        aecOn: Stats?
    ) {
        println("--- GATE ---")
        println("GATE_INPUT aecAvailable=$aecAvailable nsAvailable=$nsAvailable effectsCreated=$effectsCreated")
        println("GATE_INPUT noAecAvgRms=${noAec?.let { fmt(it.avgRms) } ?: "MISSING"} " +
                "aecOnAvgRms=${aecOn?.let { fmt(it.avgRms) } ?: "MISSING"} gateMax=${fmt(GATE_MAX_AEC_ON_AVG_RMS)}")
        val pass = aecAvailable && effectsCreated && aecOn != null &&
                aecOn.avgRms <= GATE_MAX_AEC_ON_AVG_RMS
        println("GATE_RESULT " + if (pass) "PASS" else "FAIL")
    }

    private fun capture(
        durationMs: Int,
        loop: ByteArray?,
        attachEffects: Boolean,
        createdOut: BooleanArray?,
        source: Int = MediaRecorder.AudioSource.MIC
    ): Stats {
        val rec = AudioRecord(source, RATE, IN_CHANNELS, ENCODING, REC_BUF_BYTES)
        check(rec.state == AudioRecord.STATE_INITIALIZED) { "AudioRecord not initialized" }
        val sessionId = rec.audioSessionId
        var aec: AcousticEchoCanceler? = null
        var ns: NoiseSuppressor? = null
        try {
            if (attachEffects) {
                aec = AcousticEchoCanceler.create(sessionId)
                ns = NoiseSuppressor.create(sessionId)
                // create() returned disabled effects on this device; enable explicitly.
                val aecSet = try { aec?.setEnabled(true) ?: false } catch (t: Throwable) {
                    println("WARN aec.setEnabled threw: $t"); false
                }
                val nsSet = try { ns?.setEnabled(true) ?: false } catch (t: Throwable) {
                    println("WARN ns.setEnabled threw: $t"); false
                }
                if (createdOut != null) {
                    createdOut[0] = aec?.enabled == true
                    createdOut[1] = ns?.enabled == true
                }
                println("EFFECTS attach=true sessionId=$sessionId source=$source aecCreated=${aec != null} " +
                        "aecSetEnabled=$aecSet aecEnabled=${aec?.enabled == true} " +
                        "aecHasControl=${aec?.hasControl() == true} " +
                        "nsCreated=${ns != null} nsSetEnabled=$nsSet nsEnabled=${ns?.enabled == true} " +
                        "nsHasControl=${ns?.hasControl() == true}")
            } else {
                println("EFFECTS attach=false sessionId=$sessionId source=$source (no AudioEffect on this session)")
            }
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
                println("PLAYBACK trackBufBytes=$bufSize minBufBytes=$minBuf " +
                        "streamMusicVolume=max(160, set via cmd)")
                player = Player(track, loop, end)
                player.start()
                track.play()
            }

            val captured = ByteArrayOutputStream(durationMs * RATE / 1000 * 2)
            val frame = ByteArray(FRAME_BYTES)
            while (SystemClock.elapsedRealtime() < end) {
                val n = rec.read(frame, 0, FRAME_BYTES)
                if (n > 0) {
                    captured.write(frame, 0, n)
                } else if (n < 0) {
                    println("WARN AudioRecord.read error=$n")
                    break
                }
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
            println("CAPTURE elapsedMs=$elapsed bytes=${captured.size()}")
            return computeStats(captured.toByteArray())
        } finally {
            try { aec?.release() } catch (t: Throwable) {}
            try { ns?.release() } catch (t: Throwable) {}
            rec.release()
        }
    }

    private fun computeStats(data: ByteArray): Stats {
        val s = Stats()
        s.samples = data.size / 2
        var sumSq = 0.0
        var i = 0
        while (i + 1 < data.size) {
            val v = sample(data, i)
            sumSq += v * v
            i += 2
        }
        s.overallRms = if (s.samples > 0) sqrt(sumSq / s.samples) else 0.0

        var frameSum = 0.0
        var off = 0
        while (off + FRAME_BYTES <= data.size) {
            var ss = 0.0
            var j = off
            while (j < off + FRAME_BYTES) {
                val v = sample(data, j)
                ss += v * v
                j += 2
            }
            val rms = sqrt(ss / FRAME_SAMPLES)
            frameSum += rms
            s.frames++
            if (rms > s.peakRms) s.peakRms = rms
            off += FRAME_BYTES
        }
        s.avgRms = if (s.frames > 0) frameSum / s.frames else 0.0
        return s
    }

    private fun sample(data: ByteArray, i: Int): Double {
        var v = (data[i].toInt() and 0xff) or ((data[i + 1].toInt() and 0xff) shl 8)
        if (v > 32767) v -= 65536
        return v / 32768.0
    }

    private fun printStats(phase: String, s: Stats?) {
        if (s == null) {
            println("STATS $phase MISSING")
            return
        }
        println("STATS $phase frames=${s.frames} samples=${s.samples} " +
                "avgRms=${fmt(s.avgRms)} peakRms=${fmt(s.peakRms)} overallRms=${fmt(s.overallRms)}")
    }

    private fun fmt(v: Double): String = String.format(Locale.US, "%.6f", v)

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
