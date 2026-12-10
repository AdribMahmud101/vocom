package com.vocom

object LoopRunnerTest {
    @JvmStatic
    fun main(args: Array<String>) {
        var failures = 0
        fun check(cond: Boolean, msg: String) {
            if (!cond) { println("FAIL: $msg"); failures++ }
        }

        val vad = AdaptiveVad()
        for (i in 0 until 60) check(vad.feed(0.01) == VadEvent.NONE, "idle $i")
        check(vad.feed(0.5) == VadEvent.NONE, "confirm1")
        check(vad.feed(0.5) == VadEvent.NONE, "confirm2")
        check(vad.feed(0.5) == VadEvent.SPEECH_START, "speech start")
        for (i in 0 until 10) check(vad.feed(0.5) == VadEvent.NONE, "speech $i")
        var ended = false
        for (i in 0 until 40) {
            if (vad.feed(0.0) == VadEvent.SPEECH_END) ended = true
        }
        check(ended, "speech end")

        val b = BargeinTracker()
        check(b.feed(20, false) == BargeinDecision.IGNORE, "ignore")
        check(b.feed(20, true) == BargeinDecision.PAUSE, "first loud pause")
        for (i in 0 until 16) check(b.feed(20, true) == BargeinDecision.PAUSE, "paused $i")
        check(b.feed(20, true) == BargeinDecision.CUT, "cut at 360")

        val b2 = BargeinTracker()
        check(b2.feed(20, true) == BargeinDecision.PAUSE, "pause2")
        for (i in 0 until 19) check(b2.feed(20, false) == BargeinDecision.PAUSE, "quiet $i")
        check(b2.feed(20, false) == BargeinDecision.RESUME, "resume at 400")

        val b3 = BargeinTracker()
        b3.feed(20, true)
        for (i in 0 until 18) b3.feed(20, false)
        check(b3.feed(20, false) == BargeinDecision.PAUSE, "not yet resume at 380")

        val paused = PausedPlaybackSpeech()
        repeat(2) { check(paused.feed(20, 0.2, 0.005) == BargeinDecision.PAUSE, "echo tail") }
        repeat(2) { check(paused.feed(20, 0.05, 0.005) == BargeinDecision.PAUSE, "short word") }
        check(paused.feed(20, 0.05, 0.005) == BargeinDecision.CUT, "short word cuts playback")
        paused.reset()
        repeat(2) { paused.feed(20, 0.2, 0.005) }
        repeat(19) { check(paused.feed(20, 0.005, 0.005) == BargeinDecision.PAUSE, "quiet hold") }
        check(paused.feed(20, 0.005, 0.005) == BargeinDecision.RESUME, "echo-only pause resumes")
        val playbackOnset = BargeinTracker(onsetFloor = 0.075, onsetFrames = 3)
        repeat(2) { check(playbackOnset.feed(20, 0.09, 0.005) == BargeinDecision.IGNORE, "short onset confirmation") }
        check(playbackOnset.feed(20, 0.09, 0.005) == BargeinDecision.PAUSE, "softer word pauses playback")
        val playbackPreRoll = PreRollRing(16)
        repeat(16) { playbackPreRoll.push(shortArrayOf(it.toShort())) }
        check(playbackPreRoll.preRollFrames().map { it.single().toInt() } == (0..14).toList(), "300 ms of onset retained")
        val shortWord = List(6) { 0.0981 } + List(29) { 0.0 }
        check(MarginalCaptureGate.decideTurn(shortWord, "A") == CaptureGateDecision.POSTED, "short word before endpoint silence")
        val quietQuestion = List(52) { 0.0963 } + List(135) { 0.0 }
        check(MarginalCaptureGate.decideTurn(quietQuestion, "What does CSE stand for") == CaptureGateDecision.POSTED, "recognized quiet question")
        check(MarginalCaptureGate.decideTurn(List(3) { 0.0981 } + List(32) { 0.0 }, "A") == CaptureGateDecision.REJECTED, "brief noise still rejected")
        val weakOnset = listOf(0.0421, 0.051, 0.0543) + List(26) { 0.0 }
        check(MarginalCaptureGate.decideTurn(weakOnset, "Yes.", cloudConfirmed = true) ==
                CaptureGateDecision.POSTED, "cloud-confirmed quiet word is admitted")
        check(MarginalCaptureGate.decideTurn(weakOnset, null) ==
                CaptureGateDecision.REJECTED, "quiet unrecognized capture remains rejected")
        val quietGreeting = listOf(0.038, 0.048, 0.0636, 0.052, 0.049, 0.046) + List(30) { 0.0 }
        check(MarginalCaptureGate.decideTurn(quietGreeting, "") == CaptureGateDecision.POSTED, "quiet greeting reaches offline ASR")
        val softOnset = AdaptiveVad()
        repeat(240) { softOnset.feed(0.004) }
        check(softOnset.feed(0.04) == VadEvent.NONE, "quiet onset first frame")
        check(softOnset.feed(0.04) == VadEvent.NONE, "quiet onset second frame")
        check(softOnset.feed(0.04) == VadEvent.SPEECH_START, "quiet onset captured")

        check(truncatePlayedText("one two three four", 0.5) == "one two", "trunc half")
        check(truncatePlayedText("one two three four", 1.0) == "one two three four", "trunc full")
        check(truncatePlayedText("hello world", 0.0) == "", "trunc zero")

        // (a) echo burst 0.08 RMS during playback -> no cut (seamless pause allowed)
        val pgA = BargeinTracker()
        var aCut = false
        for (i in 0 until 8) if (pgA.feed(20, 0.08, 0.01) == BargeinDecision.CUT) aCut = true
        for (i in 0 until 20) if (pgA.feed(20, 0.0, 0.01) == BargeinDecision.CUT) aCut = true
        check(!aCut, "echo burst 0.08 no cut")

        // (b) sustained 0.3 RMS >=350ms during playback -> cut
        val pgB = BargeinTracker()
        var bCut = false
        for (i in 0 until 40) if (pgB.feed(20, 0.3, 0.01) == BargeinDecision.CUT) bCut = true
        check(bCut, "sustained 0.3 cut")

        // (c) ambient speech during playback at 0.15 sustained -> cut
        val pgC = BargeinTracker()
        var cCut = false
        for (i in 0 until 40) if (pgC.feed(20, 0.15, 0.01) == BargeinDecision.CUT) cCut = true
        check(cCut, "ambient speech 0.15 cut")

        // (d) played-position truncation after a cut at ~50%
        check(truncatePlayedText("one two three four five six", 0.5) == "one two three", "trunc ~50%")

        // (e) THINKING-gate: 0.05 RMS noise burst must NOT cancel (playback-aware threshold)
    val tg = BargeinTracker()
    var tgCut = false
    for (i in 0 until 20) if (tg.feed(20, 0.05, 0.01) == BargeinDecision.CUT) tgCut = true
    check(!tgCut, "thinking-gate 0.05 no cut")

    // (f) THINKING-gate: deliberate loud speech (0.3) DOES cut
    val tg2 = BargeinTracker()
    var tg2Cut = false
    for (i in 0 until 40) if (tg2.feed(20, 0.3, 0.01) == BargeinDecision.CUT) tg2Cut = true
    check(tg2Cut, "thinking-gate 0.3 cut")

    // (g) pre-roll ring seeding: 4 pushes -> 3 pre-roll frames (excludes current)
    val pr = PreRollRing(4)
    for (i in 0 until 4) pr.push(ShortArray(882) { (i + 1).toShort() })
    check(pr.size == 4, "pre-roll ring capacity")
    check(pr.preRollFrames().size == 3, "pre-roll seeds 3 frames")
    pr.clear()
    check(pr.size == 0, "pre-roll clear")

    // (h) side buffer: seed on CUT path, discard on RESUME decision
    val sb = BargeinSideBuffer()
    sb.append(ShortArray(4) { 1 })
    check(!sb.isEmpty(), "side buffer non-empty")
    val seeded = sb.seed()
    check(seeded.size == 8, "side buffer seed bytes")
    check(sb.isEmpty(), "side buffer empty after seed")
    val sb2 = BargeinSideBuffer()
    sb2.append(ShortArray(4) { 2 })
    sb2.discard()
    check(sb2.isEmpty(), "side buffer discard")

    // (i) side-buffer CUT/RESUME decision via BargeinTracker
    val sd = BargeinTracker()
    var sawCut = false
    for (i in 0 until 40) if (sd.feed(20, 0.3, 0.01) == BargeinDecision.CUT) sawCut = true
    check(sawCut, "side-buffer cut decision")
    var sawResume = false
    val sd3 = BargeinTracker()
    sd3.feed(20, 0.3, 0.01)
    for (i in 0 until 4) sd3.feed(20, 0.3, 0.01)
    for (i in 0 until 25) if (sd3.feed(20, 0.0, 0.01) == BargeinDecision.RESUME) sawResume = true
    check(sawResume, "side-buffer resume decision")

    // ---- L1 streaming endpoint policy ----
        fun fresh(): StreamingEndpointPolicy { val p = StreamingEndpointPolicy(); p.onSpeechStart(); return p }
        fun feedSpeech(p: StreamingEndpointPolicy, ms: Int, partial: String = "hello", ep: Boolean = false) {
            var d = StreamDecision.CONTINUE
            repeat(ms / 20) { d = p.onFrame(false, partial, ep, true) }
            check(d == StreamDecision.CONTINUE, "speech keeps utterance")
        }
        fun feedSilence(p: StreamingEndpointPolicy, ms: Int, partial: String = "hello", ep: Boolean = false, avail: Boolean = true): StreamDecision {
            var d = StreamDecision.CONTINUE
            repeat(ms / 20) { d = p.onFrame(true, partial, ep, avail) }
            return d
        }

        // (L1-a) silence 500 ms + sentence punctuation -> FIRE_PUNCT
        run {
            val p = fresh(); feedSpeech(p, 1000)
            check(feedSilence(p, 500, "what time is it?") == StreamDecision.FIRE_PUNCT, "punct fires at 500ms")
        }
        // (L1-b) silence 500 ms + daemon endpoint -> FIRE_ENDPOINT
        run {
            val p = fresh(); feedSpeech(p, 1000)
            check(feedSilence(p, 500, "turn off the light", ep = true) == StreamDecision.FIRE_ENDPOINT, "endpoint fires at 500ms")
        }
        // (L1-c) hesitation 600-900 ms without punct/endpoint -> no fire
        run {
            val p = fresh(); feedSpeech(p, 1000)
            check(feedSilence(p, 900, "uh and then the") == StreamDecision.CONTINUE, "900ms hesitation no fire")
        }
        // (L1-c2) 500 ms silence, no punct and no endpoint -> no fire (beats blind VAD)
        run {
            val p = fresh(); feedSpeech(p, 1000)
            check(feedSilence(p, 500, "and then the") == StreamDecision.CONTINUE, "500ms plain no fire")
        }
        // (L1-d) hard fallback at 1200 ms regardless of partial state
        run {
            val p = fresh(); feedSpeech(p, 1000)
            check(feedSilence(p, 1200, "and then the") == StreamDecision.FIRE_HARD, "hard fallback at 1200ms")
        }
        // (L1-e) speech resume resets silence counter, same utterance continues
        run {
            val p = fresh(); feedSpeech(p, 1000)
            check(feedSilence(p, 800, "and then the") == StreamDecision.CONTINUE, "800ms hesitation no fire (resume case)")
            feedSpeech(p, 260)
            check(p.silentMs == 0, "resume resets silence counter")
            check(feedSilence(p, 500, "done.") == StreamDecision.FIRE_PUNCT, "same utterance ends text-aware after resume")
        }
        // (L1-f) daemon-absent: pure-VAD fallback fires at 500 ms regardless
        run {
            val p = fresh(); feedSpeech(p, 1000)
            var d = StreamDecision.CONTINUE
            repeat(500 / 20) { d = p.onFrame(true, "no punct here", false, false) }
            check(d == StreamDecision.FIRE_FALLBACK, "daemon-absent 500ms fallback")
        }
        // (L1-g) 15 s cap fires
        run {
            val p = fresh()
            val frames = 15000 / 20 + 5
            var d = StreamDecision.CONTINUE
            repeat(frames) {
                val nd = p.onFrame(false, "long utterance continuing", false, true)
                if (d == StreamDecision.CONTINUE) d = nd
            }
            check(d == StreamDecision.FIRE_MAX, "15s cap fires")
        }
        // (L1-h) min-speech guard: silence before 170 ms of speech must not fire
        run {
            val p = fresh()
            var d = StreamDecision.CONTINUE
            repeat(3) { d = p.onFrame(true, "hi.", true, true) }
            check(d == StreamDecision.CONTINUE, "min-speech guard")
        }
        // (L1-i) punctuation helper
        check(StreamingEndpointPolicy.endsWithSentencePunct("hello world."), "punct dot")
        check(StreamingEndpointPolicy.endsWithSentencePunct("hello?"), "punct q")
        check(StreamingEndpointPolicy.endsWithSentencePunct("wait!"), "punct bang")
        check(!StreamingEndpointPolicy.endsWithSentencePunct("hello"), "punct none")
        check(StreamingEndpointPolicy.endsWithSentencePunct("hello. "), "punct trailing space")
        check(!StreamingEndpointPolicy.endsWithSentencePunct(""), "punct empty")

        // ---- Pre-ASR marginal-capture gate ----
        // Calibration: ambient avg 0.0068/peak 0.027; fabricated triggers
        // peak ~0.0652 (gate floor 0.045 x3); real user speech 0.10-0.13.
        // (M-a) marginal seq-56/57-like series: peak ~0.065, low speech
        // ratio, short -> REJECTED (never POSTed to offline ASR).
        run {
            val rms = mutableListOf(0.050, 0.058, 0.0652)   // confirm frames
            repeat(4) { rms.add(0.060) }                    // brief plateau
            repeat(20) { rms.add(0.010) }                   // silence tail
            val stats = MarginalCaptureGate.stats(rms)
            check(stats.peak in 0.06..0.07, "M-a peak marginal ${stats.peak}")
            check(stats.ratio < MARGINAL_RATIO_MIN, "M-a ratio low ${stats.ratio}")
            check(MarginalCaptureGate.decide(stats) == CaptureGateDecision.REJECTED, "M-a marginal rejected")
        }
        // (M-b) real-speech series: 0.10-0.13 sustained -> POSTED.
        run {
            val rms = mutableListOf(0.10, 0.115, 0.13)      // onset
            repeat(20) { rms.add(0.11) }                    // sustained speech
            repeat(25) { rms.add(0.008) }                   // 500 ms silence tail
            val stats = MarginalCaptureGate.stats(rms)
            check(stats.peak >= 0.10, "M-b peak real ${stats.peak}")
            check(MarginalCaptureGate.decide(stats) == CaptureGateDecision.POSTED, "M-b real speech posted")
        }
        // (M-c) barge-in cut capture with genuine speech (side-buffer seed:
        // pre-roll + CUT-confirmed loud frames) -> POSTED.
        run {
            val rms = mutableListOf<Double>()
            repeat(3) { rms.add(0.02) }                     // pre-roll
            repeat(20) { rms.add(0.30) }                    // CUT-confirmed speech
            repeat(10) { rms.add(0.01) }                    // tail
            val stats = MarginalCaptureGate.stats(rms)
            check(MarginalCaptureGate.decide(stats) == CaptureGateDecision.POSTED, "M-c barge-in posted")
        }
        // (M-d) stream client unavailable -> loop still POSTs via pure VAD
        // (no brick): the FALLBACK decision fires, and the same real capture
        // passes the marginal gate, so the POST path stays open.
        run {
            val p = StreamingEndpointPolicy(); p.onSpeechStart()
            repeat(50) { p.onFrame(false, "hello", false, false) }  // 1000 ms speech
            var d = StreamDecision.CONTINUE
            repeat(25) { d = p.onFrame(true, "hello", false, false) }  // 500 ms silence
            check(d == StreamDecision.FIRE_FALLBACK, "M-d daemon-absent fallback fires")
            val rms = mutableListOf(0.10, 0.12, 0.115)
            repeat(15) { rms.add(0.11) }
            repeat(25) { rms.add(0.008) }
            check(MarginalCaptureGate.decide(MarginalCaptureGate.stats(rms)) == CaptureGateDecision.POSTED,
                "M-d post path open without stream client")
        }
        // (M-e) pathological captures -> REJECTED: empty, and too-short.
        run {
            check(MarginalCaptureGate.decide(MarginalCaptureGate.stats(emptyList())) == CaptureGateDecision.REJECTED,
                "M-e empty rejected")
            val short = MarginalCaptureGate.stats(listOf(0.12, 0.13, 0.12, 0.11, 0.12))
            check(short.durationMs < MARGINAL_DUR_MS_MIN, "M-e short duration")
            check(MarginalCaptureGate.decide(short) == CaptureGateDecision.REJECTED, "M-e short rejected")
        }
        // (M-f) PCM path: constant-amplitude PCM frame gives matching RMS.
        run {
            val v = (0.11 * 32768.0).toInt().toShort()
            val pcm = ByteArray(1764 * 30)                  // 30 frames of 882 samples
            val bb = java.nio.ByteBuffer.wrap(pcm).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until 882 * 30) bb.putShort(i * 2, v)
            val stats = MarginalCaptureGate.stats(MarginalCaptureGate.frameRmsFromPcm(pcm))
            check(kotlin.math.abs(stats.peak - 0.11) < 0.001, "M-f pcm peak ${stats.peak}")
            check(MarginalCaptureGate.decide(stats) == CaptureGateDecision.POSTED, "M-f pcm posted")
        }

        // ---- No-stall: stream-unavailable must not delay/block VAD fire ----
        // Models timing as pure logic: one RMS script fed to AdaptiveVad and
        // to StreamingEndpointPolicy(daemonAvailable=false); both must fire on
        // the same frame (500ms silence), i.e. no extra frames vs pure VAD.
        // (N-a) short utterance (300ms speech) + 500ms silence -> same frame.
        run {
            val script = mutableListOf<Double>()
            repeat(3) { script.add(0.20) }    // confirm -> SPEECH_START
            repeat(15) { script.add(0.20) }   // 300ms speech
            repeat(40) { script.add(0.01) }   // silence
            val vad = AdaptiveVad()
            val pol = StreamingEndpointPolicy(); pol.onSpeechStart()
            // Advance both on the confirm/speech portion so indices align:
            // vad SPEECH_START at frame 2, policy counts from onSpeechStart.
            var vadFireIdx = -1
            var polFireIdx = -1
            var speechAligned = false
            for (idx in script.indices) {
                val rms = script[idx]
                val ev = vad.feed(rms)
                if (ev == VadEvent.SPEECH_START) {
                    speechAligned = true
                    // policy was armed before the script (speech-start instant)
                }
                if (ev == VadEvent.SPEECH_END && vadFireIdx < 0) vadFireIdx = idx
                // Policy quiet gate: 0.01 RMS is quiet, 0.20 is speech.
                val quiet = rms <= 0.02
                val d = pol.onFrame(quiet, "hello", false, false)
                if (d == StreamDecision.FIRE_FALLBACK && polFireIdx < 0) polFireIdx = idx
            }
            check(speechAligned, "N-a vad speech start")
            check(vadFireIdx >= 0, "N-a vad fires")
            check(polFireIdx >= 0, "N-a fallback fires without stream")
            check(vadFireIdx == polFireIdx, "N-a no-stall: vad=$vadFireIdx fallback=$polFireIdx")
        }
        // (N-b) 500ms-silence boundary: neither fires early (499ms-equivalent).
        run {
            val pol = StreamingEndpointPolicy(); pol.onSpeechStart()
            repeat(50) { pol.onFrame(false, "hello", false, false) }  // 1000ms speech
            var firedEarly = false
            repeat(24) { if (pol.onFrame(true, "hello", false, false) == StreamDecision.FIRE_FALLBACK) firedEarly = true }
            check(!firedEarly, "N-b not early at 480ms")
            check(pol.onFrame(true, "hello", false, false) == StreamDecision.FIRE_FALLBACK, "N-b fires at 500ms")
        }

    if (failures == 0) println("PASS: LoopRunner VAD/barge-in/truncation tests")
        else { println("FAIL: $failures assertion(s) failed"); System.exit(1) }
    }
}
