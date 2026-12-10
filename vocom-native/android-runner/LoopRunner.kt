package com.vocom

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*
import kotlin.system.exitProcess

enum class VadEvent { NONE, SPEECH_START, SPEECH_END }
enum class BargeinDecision { IGNORE, PAUSE, CUT, RESUME }
enum class LoopState { IDLE, LISTENING, THINKING, SPEAKING, PAUSED_SPEAKING }

// ---------------------------------------------------------------------------
// Pre-ASR marginal-capture gate (pure logic; LoopAndroid runs it before POST).
//
// Why: offline GigaAM fabricated transcripts on marginal noise-floor
// captures nobody spoke (seq 56/57 — the agent answered one out loud).
// Measured bracket (on-device, 2026-11-30):
//   - ambient probes:        avg RMS 0.0068, peak 0.027
//   - fabricated triggers:   triggering frame RMS 0.0652 (gate floor 0.045,
//                             3 confirm frames) — just above the VAD floor,
//                             low speech-frame ratio, short captures
//   - real user speech:      RMS 0.10-0.13, sustained
// The baseline admits captures when all three hold: peak RMS >= MARGINAL_PEAK_MIN
// (midpoint of the 0.0652 false-trigger vs 0.10 real-speech bracket, ~0.08),
// speech-frame ratio >= MARGINAL_RATIO_MIN (short real words like "да" still
// carry ~0.4 once the 500 ms silence tail is counted), and total capture
// duration >= MARGINAL_DUR_MS_MIN. The turn gate also considers recognized
// streaming speech and measures short words without endpointing silence.
// ---------------------------------------------------------------------------

/** Frame RMS used by the baseline capture gate. */
const val MARGINAL_SPEECH_FRAME_RMS = 0.045
/** Minimum peak frame RMS for a capture to be POSTed (0.0652 false / 0.10 real). */
const val MARGINAL_PEAK_MIN = 0.08
/** Minimum speech-frame ratio (speech frames / total frames) to POST. */
const val MARGINAL_RATIO_MIN = 0.30
/** Minimum total capture duration in ms to POST. */
const val MARGINAL_DUR_MS_MIN = 250
/** Frame duration used for capture statistics (20 ms @ 44.1 kHz). */
const val MARGINAL_FRAME_MS = 20

enum class CaptureGateDecision { POSTED, REJECTED }

/** Cheap capture statistics behind the marginal-capture gate. */
data class CaptureStats(
    val peak: Double,
    val ratio: Double,
    val durationMs: Int,
    val frameCount: Int
)

object MarginalCaptureGate {
    fun decideTurn(frameRms: List<Double>, finalText: String?, cloudConfirmed: Boolean = false): CaptureGateDecision {
        val full = stats(frameRms)
        if (decide(full) == CaptureGateDecision.POSTED) return CaptureGateDecision.POSTED
        val shortSpeechFloor = 0.022
        val voicedFrames = frameRms.count { it > shortSpeechFloor }
        val recognizedCharacters = finalText?.count { it.isLetterOrDigit() } ?: 0
        if (cloudConfirmed && recognizedCharacters >= 2 && voicedFrames >= 3) {
            return CaptureGateDecision.POSTED
        }
        if (full.durationMs < MARGINAL_DUR_MS_MIN || voicedFrames < 5) {
            return CaptureGateDecision.REJECTED
        }
        if (recognizedCharacters >= 2) return CaptureGateDecision.POSTED
        // Endpointing adds silence after the last spoken frame. Assess the
        // short-word fallback over the speech span while keeping the full PCM.
        val first = frameRms.indexOfFirst { it > shortSpeechFloor }
        val last = frameRms.indexOfLast { it > shortSpeechFloor }
        val voicedRatio = voicedFrames.toDouble() / (last - first + 1)
        return if (full.peak >= 0.06 && voicedRatio >= 0.5) {
            CaptureGateDecision.POSTED
        } else {
            CaptureGateDecision.REJECTED
        }
    }

    /** Statistics from per-frame RMS values (20 ms frames by default). */
    fun stats(frameRms: List<Double>, frameMs: Int = MARGINAL_FRAME_MS): CaptureStats {
        if (frameRms.isEmpty()) return CaptureStats(0.0, 0.0, 0, 0)
        val peak = frameRms.maxOrNull() ?: 0.0
        val speechFrames = frameRms.count { it > MARGINAL_SPEECH_FRAME_RMS }
        return CaptureStats(
            peak = peak,
            ratio = speechFrames.toDouble() / frameRms.size.toDouble(),
            durationMs = frameRms.size * frameMs,
            frameCount = frameRms.size
        )
    }

    /** POST only when peak, speech ratio and duration all clear the bracket. */
    fun decide(stats: CaptureStats): CaptureGateDecision =
        if (stats.peak >= MARGINAL_PEAK_MIN &&
            stats.ratio >= MARGINAL_RATIO_MIN &&
            stats.durationMs >= MARGINAL_DUR_MS_MIN
        ) CaptureGateDecision.POSTED else CaptureGateDecision.REJECTED

    /**
     * Per-frame RMS from a raw PCM16LE capture ([frameBytes] per frame,
     * 1764 = 882 samples * 2 B at 44.1 kHz). A trailing partial frame with at
     * least one sample is included; empty input yields an empty list (and
     * therefore a REJECTED decision).
     */
    fun frameRmsFromPcm(pcm: ByteArray, frameBytes: Int = 1764): List<Double> {
        if (pcm.isEmpty() || frameBytes <= 0) return emptyList()
        val out = ArrayList<Double>()
        val bb = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN)
        var off = 0
        while (off + 2 <= pcm.size) {
            val end = minOf(off + frameBytes, pcm.size)
            val n = (end - off) / 2
            if (n <= 0) break
            var sum = 0.0
            for (i in 0 until n) {
                val v = bb.getShort(off + i * 2).toDouble() / 32768.0
                sum += v * v
            }
            out.add(sqrt(sum / n))
            off = end
        }
        return out
    }
}

data class VadConfig(
    val minSpeechMs: Int = 170,
    val silenceMs: Int = 500,
    val maxSpeechMs: Int = 15000,
    val preRollMs: Int = 80,
    val speechConfirmFrames: Int = 3,
    val speechFloor: Double = 0.035,
    val speechFactor: Double = 5.0,
    val silenceFactor: Double = 3.0,
    val noiseFloorMin: Double = 0.002,
    val noiseFloorMax: Double = 0.03,
    val initNoise: Double = 0.02,
    val frameMs: Int = 20
)

class AdaptiveVad(val config: VadConfig = VadConfig()) {
    var noise: Double = config.initNoise
    var speaking: Boolean = false
    var speechMs: Int = 0
    var silentMs: Int = 0
    var above: Int = 0
    val frameMs: Int = config.frameMs

    companion object {
        fun rms(samples: ShortArray): Double {
            if (samples.isEmpty()) return 0.0
            var sum = 0.0
            for (s in samples) {
                val v = s.toDouble() / 32768.0
                sum += v * v
            }
            return sqrt(sum / samples.size)
        }

        fun rms(samples: IntArray): Double {
            if (samples.isEmpty()) return 0.0
            var sum = 0.0
            for (s in samples) {
                val v = s.toDouble() / 32768.0
                sum += v * v
            }
            return sqrt(sum / samples.size)
        }
    }

    fun speechThreshold(): Double = max(config.speechFloor, config.speechFactor * noise)
    fun silenceThreshold(): Double = max(0.012, config.silenceFactor * noise)

    fun frameIsLoud(rmsValue: Double): Boolean = rmsValue > speechThreshold()
    fun frameIsLoud(samples: ShortArray): Boolean = frameIsLoud(rms(samples))
    fun isQuiet(rmsValue: Double): Boolean = rmsValue < silenceThreshold()
    fun isQuiet(samples: ShortArray): Boolean = isQuiet(rms(samples))

    val playbackConfirmFrames: Int = 4
    fun playbackThreshold(): Double = max(0.12, 8.0 * noise)
    fun playbackFrameIsLoud(rmsValue: Double): Boolean = rmsValue > playbackThreshold()
    fun playbackFrameIsLoud(samples: ShortArray): Boolean = playbackFrameIsLoud(rms(samples))

    fun feed(rmsValue: Double): VadEvent {
        if (!speaking) {
            val threshold = speechThreshold()
            if (rmsValue > threshold) {
                above += 1
                if (above >= config.speechConfirmFrames) {
                    speaking = true
                    above = 0
                    speechMs = 0
                    silentMs = 0
                    return VadEvent.SPEECH_START
                }
            } else {
                above = 0
            }
            noise = (noise * 0.99 + rmsValue * 0.01).coerceIn(config.noiseFloorMin, config.noiseFloorMax)
            return VadEvent.NONE
        } else {
            speechMs += frameMs
            val st = silenceThreshold()
            if (rmsValue > st) {
                silentMs = 0
            } else {
                silentMs += frameMs
            }
            val minOk = speechMs >= config.minSpeechMs
            if ((silentMs >= config.silenceMs && minOk) || speechMs >= config.maxSpeechMs) {
                speaking = false
                silentMs = 0
                return VadEvent.SPEECH_END
            }
            return VadEvent.NONE
        }
    }

    fun feed(samples: ShortArray): VadEvent = feed(rms(samples))
    fun feed(samples: IntArray): VadEvent = feed(rms(samples))

    fun reset() {
        speaking = false
        speechMs = 0
        silentMs = 0
        above = 0
        noise = config.initNoise
    }
}

data class BargeinConfig(val confirmMs: Int = 350, val resumeWindowMs: Int = 400)

class BargeinTracker(
    val config: BargeinConfig = BargeinConfig(),
    private val onsetFloor: Double = 0.12,
    private val onsetFrames: Int = 4
) {
    private var paused: Boolean = false
    private var loudMs: Int = 0
    private var pausedMs: Int = 0
    private var consecutiveLoud: Int = 0

    /** Read-only view of the current loud-frame confirm run (for logging only). */
    val loudFrames: Int get() = consecutiveLoud

    fun reset() {
        paused = false
        loudMs = 0
        pausedMs = 0
        consecutiveLoud = 0
    }

    fun feed(frameMs: Int, active: Boolean): BargeinDecision {
        if (!paused) {
            if (active) {
                paused = true
                loudMs = frameMs
                pausedMs = 0
                return BargeinDecision.PAUSE
            }
            return BargeinDecision.IGNORE
        } else if (active) {
            loudMs += frameMs
            if (loudMs >= config.confirmMs) {
                paused = false
                loudMs = 0
                pausedMs = 0
                return BargeinDecision.CUT
            }
            return BargeinDecision.PAUSE
        } else {
            pausedMs += frameMs
            if (pausedMs >= config.resumeWindowMs) {
                paused = false
                loudMs = 0
                pausedMs = 0
                return BargeinDecision.RESUME
            }
            return BargeinDecision.PAUSE
        }
    }

    fun feed(frameMs: Int, rms: Double, noise: Double = 0.02): BargeinDecision {
        val threshold = onsetThreshold(noise)
        if (rms > threshold) {
            consecutiveLoud += 1
        } else {
            consecutiveLoud = 0
        }
        val active = consecutiveLoud >= onsetFrames
        return feed(frameMs, active)
    }

    fun onsetThreshold(noise: Double): Double = max(onsetFloor, noise * 8.0)

    companion object {
        fun playbackLoudThreshold(noise: Double): Double = max(0.12, noise * 8.0)
    }
}


/**
 * Pre-roll ring buffer: keeps the last [capacityFrames] frames so the first
 * ~60-80 ms of an utterance can be prepended to turnPcm at SPEECH_START.
 * The current (triggering) frame is retained as the last entry; callers should
 * seed with [preRollFrames] (all entries except the current one).
 */
class PreRollRing(val capacityFrames: Int = 4) {
    private val buf = ArrayDeque<ShortArray>()
    fun push(frame: ShortArray) {
        buf.addLast(frame.copyOf())
        while (buf.size > capacityFrames) buf.removeFirst()
    }
    fun preRollFrames(): List<ShortArray> =
        if (buf.isEmpty()) emptyList() else buf.dropLast(1).map { it.copyOf() }
    fun clear() { buf.clear() }
    val size: Int get() = buf.size
}

/**
 * Side buffer for speech captured during barge-in confirmation (PAUSE -> CUT).
 * On CUT the buffered frames seed the new turn; on RESUME they are discarded.
 */
class BargeinSideBuffer {
    private val buf = ByteArrayOutputStream()
    fun append(samples: ShortArray) {
        val bb = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) bb.putShort(s)
        buf.write(bb.array())
    }
    fun sizeBytes(): Int = buf.size()
    fun isEmpty(): Boolean = buf.size() == 0
    fun seed(): ByteArray {
        val b = buf.toByteArray()
        buf.reset()
        return b
    }
    fun discard() { buf.reset() }
}

class PausedPlaybackSpeech {
    private var elapsedMs = 0
    private var voicedMs = 0
    private var quietMs = 0

    fun reset() {
        elapsedMs = 0
        voicedMs = 0
        quietMs = 0
    }

    fun feed(frameMs: Int, rms: Double, noise: Double): BargeinDecision {
        elapsedMs += frameMs
        if (elapsedMs <= 40) return BargeinDecision.PAUSE
        if (rms > max(0.03, noise * 4.0)) {
            quietMs = 0
            voicedMs += frameMs
            if (voicedMs >= 60) return BargeinDecision.CUT
        } else {
            quietMs += frameMs
            if (quietMs >= 400) return BargeinDecision.RESUME
        }
        return BargeinDecision.PAUSE
    }
}

typealias PlaybackBargeinTracker = BargeinTracker
typealias PlaybackBargeinGate = BargeinTracker
typealias PlaybackGate = BargeinTracker
typealias EchoImmuneGate = BargeinTracker

fun playbackLoudThreshold(noise: Double): Double = max(0.12, noise * 8.0)

// ---------------------------------------------------------------------------
// L1 streaming endpoint policy (pure decision core, host-unit-testable).
//
// Replaces the blind 500 ms amplitude timer when the stream-asr daemon is
// available: the turn ends on text-aware evidence — sentence punctuation in
// the live ASR partial or a daemon IsEndpoint — once 500 ms of silence has
// accumulated, with a 1200 ms hard fallback regardless of partial state.
// Mid-utterance hesitations (600-900 ms) never fire: no punct/endpoint then.
// When the daemon is absent, behaviour degrades to the historical pure-VAD
// rule (500 ms of silence ends the turn) so the loop never bricks.
// Speech resume resets the silence counter and continues the same utterance.
// ---------------------------------------------------------------------------

enum class StreamDecision { CONTINUE, FIRE_PUNCT, FIRE_ENDPOINT, FIRE_HARD, FIRE_MAX, FIRE_FALLBACK }

data class StreamPolicyConfig(
    val softSilenceMs: Int = 500,
    val hardSilenceMs: Int = 1200,
    val minSpeechMs: Int = 170,
    val maxSpeechMs: Int = 15000,
    val frameMs: Int = 20
)

class StreamingEndpointPolicy(val config: StreamPolicyConfig = StreamPolicyConfig()) {
    var speaking: Boolean = false
        private set
    var speechMs: Int = 0
        private set
    var silentMs: Int = 0
        private set

    fun onSpeechStart() {
        speaking = true
        speechMs = 0
        silentMs = 0
    }

    fun onSpeechReset() {
        speaking = false
        speechMs = 0
        silentMs = 0
    }

    /**
     * Advance one 20 ms frame. [quiet] is the amplitude gate result for the
     * frame; [partial] / [isEndpoint] are the latest daemon values (may be
     * ~320 ms stale by design). Returns the end-pointing decision for this
     * frame; a firing decision resets the policy for the next utterance.
     */
    fun onFrame(
        quiet: Boolean,
        partial: String,
        isEndpoint: Boolean,
        daemonAvailable: Boolean
    ): StreamDecision {
        if (!speaking) return StreamDecision.CONTINUE
        speechMs += config.frameMs
        silentMs = if (quiet) silentMs + config.frameMs else 0
        if (speechMs >= config.maxSpeechMs) {
            onSpeechReset()
            return StreamDecision.FIRE_MAX
        }
        val minOk = speechMs >= config.minSpeechMs
        if (!daemonAvailable) {
            // Pure-VAD fallback: exactly the historical blind-500 behaviour.
            if (silentMs >= config.softSilenceMs && minOk) {
                onSpeechReset()
                return StreamDecision.FIRE_FALLBACK
            }
            return StreamDecision.CONTINUE
        }
        if (silentMs >= config.hardSilenceMs && minOk) {
            onSpeechReset()
            return StreamDecision.FIRE_HARD
        }
        if (silentMs >= config.softSilenceMs && minOk) {
            if (endsWithSentencePunct(partial)) {
                onSpeechReset()
                return StreamDecision.FIRE_PUNCT
            }
            if (isEndpoint) {
                onSpeechReset()
                return StreamDecision.FIRE_ENDPOINT
            }
        }
        return StreamDecision.CONTINUE
    }

    companion object {
        fun endsWithSentencePunct(partial: String): Boolean {
            val t = partial.trimEnd()
            if (t.isEmpty()) return false
            return t[t.length - 1] in ".?!"
        }
    }
}

fun truncatePlayedText(text: String, playedRatio: Double): String {
    val ratio = playedRatio.coerceIn(0.0, 1.0)
    val words = text.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
    val keep = (words.size.toDouble() * ratio).roundToInt()
    return words.take(keep).joinToString(" ")
}

object LoopRunner {
    @JvmStatic
    fun main(args: Array<String>) {
        // Delegate to the Android I/O loop when present (device). Reflection
        // keeps this module pure-JVM compilable without Android classes.
        try {
            val cls = Class.forName("com.vocom.LoopAndroid")
            val m = cls.getMethod("main", Array<String>::class.java)
            m.invoke(null, args)
            return
        } catch (e: ClassNotFoundException) {
            // Pure-JVM host: nothing to do.
        } catch (e: Throwable) {
            println("LoopAndroid delegation failed: $e")
        }
        println("LoopRunner ready (pure decision core)")
        exitProcess(0)
    }
}
