package com.vocom

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.net.LocalSocket
import android.net.LocalSocketAddress
import android.os.Looper
import android.os.SystemClock
import android.system.Os
import android.system.OsConstants
import android.system.StructTimeval
import java.io.BufferedReader
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.max
import kotlin.system.exitProcess

object LoopAndroid {
    private const val RATE = 44100
    private const val IN_CHANNELS = AudioFormat.CHANNEL_IN_MONO
    private const val OUT_CHANNELS = AudioFormat.CHANNEL_OUT_MONO
    private const val ENCODING = AudioFormat.ENCODING_PCM_16BIT
    private const val FRAME_SAMPLES = 882
    private const val FRAME_BYTES = FRAME_SAMPLES * 2
    private const val REC_BUF_BYTES = 14112
    private const val TURN_URL = "http://127.0.0.1:18080/turn"
    private const val STOP_FILE = "/data/local/tmp/vocom-edge/voice.stop"

    /** L1 streaming end-pointing: daemon socket + batch size (16 x 20 ms =
     * 320 ms, matching the streaming model's chunk mode). */
    private const val STREAM_SOCKET_PATH = "/data/local/tmp/stream-asr/stream.sock"
    private const val STREAM_BATCH_FRAMES = 16
    private const val TSE_SOCKET_PATH = "/data/local/tmp/stream-asr/tse.sock"
    private const val TSE_BATCH_FRAMES = 3 // 60 ms @ 44.1 kHz -> ~36 ms compute on SD8G2

    private val vad = AdaptiveVad(VadConfig(speechFloor = 0.022, silenceMs = 700))
    private val bargein = BargeinTracker()
    private val playbackOnset = BargeinTracker(onsetFloor = 0.075, onsetFrames = 3)
    private val pausedPlaybackSpeech = PausedPlaybackSpeech()

    @Volatile private var state: LoopState = LoopState.LISTENING
    @Volatile private var running = true
    @Volatile private var playbackGuardUntil = 0L
    @Volatile private var capturing = false
    @Volatile private var speechMs = 0
    private val turnPcm = ByteArrayOutputStream()
    private var assemblyStream: AssemblyStream? = null
    private val preRollRing = PreRollRing(16)
    private val playbackPreRoll = PreRollRing(33)
    private val sideBuffer = BargeinSideBuffer()
    @Volatile private var sideBufferActive = false
    private val history = mutableListOf<Pair<String, String>>()

    @Volatile private var processingTurn = false
    @Volatile private var cancelTurn = false

    @Volatile private var replyText = ""
    @Volatile private var replyTotalMs = 0L
    @Volatile private var replyPlayedMs = 0L

    @Volatile private var playbackInterrupted = false
    @Volatile private var playbackCut = false
    private var playbackThread: Thread? = null
    private var playbackStartWall = 0L
    private var playbackBaseOffset = 0L
    private var playbackBaseHead = 0
    private var playbackBaseMs = 0L
    private var replyPcm: ByteArray = ByteArray(0)

    private val splitBluetoothAudio = File("/data/local/tmp/vocom-edge/bluetooth-mic-speaker").exists()
    private var speaker: AudioDeviceInfo? = null
    private var bluetoothAudioManager: AudioManager? = null
    private var audioRecord: AudioRecord? = null
    private var audioTrack: AudioTrack? = null
    private var replyRate = RATE
    private var trackRate = RATE
    private var trackGain = 1f

    // L1 streaming end-pointing state (AssemblyAI primary, local stream-asr fallback).
    private val streamClient = StreamAsrClient(STREAM_SOCKET_PATH)
    private val streamPolicy = StreamingEndpointPolicy(
        StreamPolicyConfig(softSilenceMs = 700, hardSilenceMs = 1400)
    )
    @Volatile private var streamAvailable = false
    @Volatile private var streamActive = false
    @Volatile private var cloudEndpointActive = false
    @Volatile private var latestPartial = ""
    @Volatile private var latestEndpoint = false
    private val streamBatch = ByteArrayOutputStream()
    private var streamBatchFrames = 0
    @Volatile private var streamHoldLogged = false
    @Volatile private var activeTurnCloud: AssemblyStream? = null

    // Target Speaker Extraction (VoxLock) optional front-end filter.
    private val tseClient = TseClient(TSE_SOCKET_PATH)
    @Volatile private var tseAvailable = false
    private val tseInBatch = ByteArrayOutputStream(FRAME_BYTES * TSE_BATCH_FRAMES)
    private var tseInFrames = 0
    private var tseOutCarry = ShortArray(0)

    @JvmStatic
    fun main(args: Array<String>) {
        println("LoopAndroid starting (full-duplex voice loop)")
        val gain = (System.getenv("VOCOM_GAIN") ?: "1.0").toFloatOrNull() ?: 1.0f
        try {
            setupAudio(gain)
            Thread(::maintainStreamConnection, "stream-asr-connect").apply {
                isDaemon = true
                start()
            }
            Thread(::maintainTseConnection, "vocom-tse-connect").apply {
                isDaemon = true
                start()
            }
            runLoop()
        } catch (t: Throwable) {
            println("LoopAndroid FATAL: $t")
            t.printStackTrace()
        } finally {
            try { audioRecord?.stop() } catch (_: Throwable) {}
            try { audioRecord?.release() } catch (_: Throwable) {}
            try { audioTrack?.stop() } catch (_: Throwable) {}
            try { audioTrack?.release() } catch (_: Throwable) {}
            bluetoothAudioManager?.clearCommunicationDevice()
            exitProcess(0)
        }
    }

    private fun audioDevices(flags: Int): Array<AudioDeviceInfo> {
        // The headless app_process runner has no application Context.
        @Suppress("UNCHECKED_CAST")
        return AudioManager::class.java.getMethod("getDevicesStatic", Int::class.javaPrimitiveType)
            .invoke(null, flags) as Array<AudioDeviceInfo>
    }

    private fun requestBluetoothVoiceLink() {
        if (Looper.myLooper() == null) Looper.prepare()
        val activityThread = Class.forName("android.app.ActivityThread")
        val thread = activityThread.getDeclaredConstructor().apply { isAccessible = true }.newInstance()
        val context = activityThread.getMethod("getSystemContext").invoke(thread) as Context
        val manager = context.getSystemService(AudioManager::class.java)
        val headset = manager.availableCommunicationDevices
            .singleOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
        checkNotNull(headset) { "Expected one Bluetooth communication device" }
        bluetoothAudioManager = manager
        check(manager.setCommunicationDevice(headset)) { "Bluetooth voice link request rejected" }
    }

    private fun preferSpeaker(track: AudioTrack) {
        speaker?.let { check(track.setPreferredDevice(it)) { "Speaker preference rejected" } }
    }

    private fun setupAudio(gain: Float) {
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            RATE, IN_CHANNELS, ENCODING, REC_BUF_BYTES
        )
        check(rec.state == AudioRecord.STATE_INITIALIZED) { "AudioRecord not initialized" }
        audioRecord = rec
        if (splitBluetoothAudio) {
            speaker = audioDevices(AudioManager.GET_DEVICES_OUTPUTS)
                .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
            try {
                requestBluetoothVoiceLink()
                val mic = audioDevices(AudioManager.GET_DEVICES_INPUTS)
                    .singleOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
                checkNotNull(mic) { "Expected one Bluetooth headset microphone" }
                check(rec.setPreferredDevice(mic)) { "Bluetooth mic preference rejected" }
            } catch (e: Exception) {
                bluetoothAudioManager?.clearCommunicationDevice()
                bluetoothAudioManager = null
                println("Bluetooth mic unavailable, using default input: ${e.message}")
            }
        }
        val sessionId = rec.audioSessionId
        try {
            val aec = AcousticEchoCanceler.create(sessionId)
            aec?.setEnabled(true)
            println("AEC created=${aec != null} enabled=${aec?.enabled == true}")
        } catch (t: Throwable) { println("AEC attach failed: $t") }
        try {
            val ns = NoiseSuppressor.create(sessionId)
            ns?.setEnabled(true)
            println("NS created=${ns != null} enabled=${ns?.enabled == true}")
        } catch (t: Throwable) { println("NS attach failed: $t") }

        val minBuf = AudioTrack.getMinBufferSize(RATE, OUT_CHANNELS, ENCODING)
        val bufSize = max(minBuf, REC_BUF_BYTES)
        val attrs = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()
        val format = AudioFormat.Builder()
            .setSampleRate(RATE)
            .setChannelMask(OUT_CHANNELS)
            .setEncoding(ENCODING)
            .build()
        val track = AudioTrack.Builder()
            .setAudioAttributes(attrs)
            .setAudioFormat(format)
            .setBufferSizeInBytes(bufSize)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
        check(track.state == AudioTrack.STATE_INITIALIZED) { "AudioTrack not initialized" }
        preferSpeaker(track)
        track.setVolume(gain.coerceIn(0f, 1f))
        track.play()
        audioTrack = track
        trackRate = RATE
        trackGain = gain.coerceIn(0f, 1f)

        rec.startRecording()
        if (splitBluetoothAudio) println("Bluetooth test input type=${rec.routedDevice?.type}")
        state = LoopState.LISTENING
        println("LoopAndroid audio ready gain=$gain")
    }

    // Rebuild the playback AudioTrack when the reply's sample rate differs
    // (Paradee replies at 24 kHz; mic capture always stays 44.1 kHz).
    private fun ensurePlaybackTrack(rate: Int) {
        if (audioTrack != null && rate == trackRate) return
        try { audioTrack?.pause() } catch (_: Throwable) {}
        try { audioTrack?.flush() } catch (_: Throwable) {}
        try { audioTrack?.release() } catch (_: Throwable) {}
        val minBuf = AudioTrack.getMinBufferSize(rate, OUT_CHANNELS, ENCODING)
        val bufSize = max(minBuf, REC_BUF_BYTES)
        val attrs = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()
        val format = AudioFormat.Builder()
            .setSampleRate(rate)
            .setChannelMask(OUT_CHANNELS)
            .setEncoding(ENCODING)
            .build()
        val track = AudioTrack.Builder()
            .setAudioAttributes(attrs)
            .setAudioFormat(format)
            .setBufferSizeInBytes(bufSize)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
        check(track.state == AudioTrack.STATE_INITIALIZED) { "AudioTrack not initialized" }
        preferSpeaker(track)
        track.setVolume(trackGain)
        track.play()
        audioTrack = track
        trackRate = rate
        println("playback track rebuilt rate=$rate")
    }

    private fun runLoop() {
        val rec = audioRecord ?: return
        val frame = ShortArray(FRAME_SAMPLES)
        while (running) {
            if (File(STOP_FILE).exists()) {
                println("voice.stop detected -> exiting")
                running = false
                break
            }
            val n = rec.read(frame, 0, FRAME_SAMPLES)
            if (n <= 0) {
                if (n < 0) println("AudioRecord.read error=$n")
                continue
            }
            val samples = if (n == FRAME_SAMPLES) frame else frame.copyOf(n)
            if (tseAvailable) {
                feedThroughTse(samples)
            } else {
                handleFrame(samples)
            }
        }
    }

    private fun maintainTseConnection() {
        var loggedUnavailable = false
        while (running) {
            if (!tseAvailable) {
                val ok = tseClient.connectOnce()
                if (ok) {
                    println("TSE connect available=true path=$TSE_SOCKET_PATH")
                    loggedUnavailable = false
                    tseAvailable = true
                } else if (!loggedUnavailable) {
                    println("TSE unavailable (passthrough active): ${tseClient.lastError}")
                    loggedUnavailable = true
                }
            }
            Thread.sleep(2_000)
        }
    }

    private fun feedThroughTse(samples: ShortArray) {
        val bb = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) bb.putShort(s)
        tseInBatch.write(bb.array())
        tseInFrames++
        if (tseInFrames < TSE_BATCH_FRAMES) return
        val batchBytes = tseInBatch.toByteArray()
        tseInBatch.reset()
        tseInFrames = 0
        val isolated = tseClient.processBatch(batchBytes)
        if (isolated == null) {
            println("TSE process failed (${tseClient.lastError}) -> passthrough fallback")
            tseAvailable = false
            tseOutCarry = ShortArray(0)
            // Deliver raw batch so speech is never lost on fallback.
            val rawBb = ByteBuffer.wrap(batchBytes).order(ByteOrder.LITTLE_ENDIAN)
            val totalShorts = batchBytes.size / 2
            var off = 0
            while (off + FRAME_SAMPLES <= totalShorts) {
                val f = ShortArray(FRAME_SAMPLES) { rawBb.getShort((off + it) * 2) }
                handleFrame(f)
                off += FRAME_SAMPLES
            }
            return
        }
        val combined = if (tseOutCarry.isEmpty()) isolated else tseOutCarry + isolated
        var off = 0
        while (off + FRAME_SAMPLES <= combined.size) {
            handleFrame(combined.copyOfRange(off, off + FRAME_SAMPLES))
            off += FRAME_SAMPLES
        }
        tseOutCarry = if (off < combined.size) combined.copyOfRange(off, combined.size) else ShortArray(0)
    }

    private fun handleFrame(samples: ShortArray) {
        when (state) {
            LoopState.IDLE -> {}
            LoopState.LISTENING -> handleListening(samples)
            LoopState.THINKING -> handleThinking(samples)
            LoopState.SPEAKING -> handleSpeaking(samples)
            LoopState.PAUSED_SPEAKING -> handlePausedSpeaking(samples)
        }
    }

    private fun handleListening(samples: ShortArray) {
        if (!capturing) {
            preRollRing.push(samples)
            if (SystemClock.elapsedRealtime() < playbackGuardUntil) return
        }
        // L1: while capturing under the streaming policy, consult AssemblyAI
        // live partials/endpoint (or local stream-asr fallback) BEFORE the
        // amplitude VAD. A firing decision ends the turn here.
        if (capturing && streamPolicy.speaking && (cloudEndpointActive || streamActive)) {
            val endpointAvailable = if (cloudEndpointActive) {
                val cloud = assemblyStream
                if (cloud != null && cloud.isLive()) {
                    latestPartial = cloud.latestPartial
                    latestEndpoint = cloud.latestEndpoint
                    true
                } else {
                    cloudEndpointActive = false
                    false
                }
            } else {
                streamPushPcm(samples)
                streamAvailable
            }
            val quiet = vad.isQuiet(samples)
            if (!quiet) streamHoldLogged = false
            val d = streamPolicy.onFrame(quiet, latestPartial, latestEndpoint, endpointAvailable)
            if (d != StreamDecision.CONTINUE) {
                appendPcm(samples)
                endTurnViaStream(d, samples)
                return
            }
        }
        when (vad.feed(samples)) {
            VadEvent.SPEECH_START -> {
                val rms = AdaptiveVad.rms(samples)
                val noise = vad.noise
                val threshold = vad.speechThreshold()
                println("SPEECH_START idle rms=${fmtRms(rms)} noise=${fmtLevel(noise)} " +
                        "threshold=${fmtLevel(threshold)} confirm=${vad.config.speechConfirmFrames}")
                capturing = true
                speechMs = vad.frameMs
                turnPcm.reset()
                assemblyStream?.cancel()
                assemblyStream = AssemblyStream()
                // pre-roll seeding: prepend buffered onset frames to turnPcm
                for (f in preRollRing.preRollFrames()) appendPcm(f)
                appendPcm(samples)
                // L1: start streaming endpointing (AssemblyAI primary, local fallback).
                streamStart(preRollRing.preRollFrames(), samples)
                preRollRing.clear()
            }
            VadEvent.NONE -> {
                if (capturing) {
                    speechMs += vad.frameMs
                    appendPcm(samples)
                }
            }
            VadEvent.SPEECH_END -> {
                if (streamPolicy.speaking && (cloudEndpointActive || streamActive)) {
                    // L1 policy evaluated this frame and said CONTINUE (a
                    // firing decision ends the turn above): this is a
                    // mid-utterance hesitation. Keep capturing and restore
                    // the amplitude VAD so its silence counter resumes from
                    // the policy's count.
                    vad.speaking = true
                    vad.silentMs = streamPolicy.silentMs
                    if (!streamHoldLogged) {
                        streamHoldLogged = true
                        logStreamDecision("HOLD", samples)
                    }
                } else {
                    capturing = false
                    preRollRing.clear()
                    bargein.reset()
                    streamPolicy.onSpeechReset()
                    streamActive = false
                    cloudEndpointActive = false
                    dispatchCapturedTurn()
                }
            }
        }
    }

    private fun appendPcm(samples: ShortArray) {
        val bb = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) bb.putShort(s)
        appendPcm(bb.array())
    }

    private fun appendPcm(pcm: ByteArray) {
        turnPcm.write(pcm)
        assemblyStream?.append(pcm)
    }

    private fun appendToSideBuffer(samples: ShortArray) {
        sideBuffer.append(samples)
    }

    // -- L1 streaming end-pointing -------------------------------------------

    // The capture thread owns the connection while it is available. Publish
    // availability only after the background handshake has finished.
    private fun maintainStreamConnection() {
        while (true) {
            if (!streamAvailable) {
                val ready = streamClient.connectOnce() && streamClient.reset()
                println("STREAM connect available=$ready reason=${streamClient.lastError} path=$STREAM_SOCKET_PATH")
                streamAvailable = ready
            }
            Thread.sleep(1_000)
        }
    }

    /** Arm streaming endpointing for this utterance (AssemblyAI primary, local fallback). */
    private fun streamStart(preRoll: List<ShortArray>, current: ShortArray?) {
        streamPolicy.onSpeechStart()
        latestPartial = ""
        latestEndpoint = false
        streamBatch.reset()
        streamBatchFrames = 0
        streamHoldLogged = false
        if (assemblyStream?.isLive() == true) {
            cloudEndpointActive = true
            streamActive = false
            println("STREAM start source=assemblyai available=true")
            return
        }
        cloudEndpointActive = false
        if (!streamAvailable) {
            streamActive = false
            println("STREAM start available=false reason=not-connected pure-VAD fallback path=$STREAM_SOCKET_PATH")
            return
        }
        val ok = streamClient.reset()
        streamAvailable = ok
        streamActive = ok
        println("STREAM start available=$ok reason=${streamClient.lastError} path=$STREAM_SOCKET_PATH")
        if (ok) {
            for (f in preRoll) streamPushPcm(f)
            if (current != null) streamPushPcm(current)
        }
    }

    /** Append one 20 ms frame to the daemon batch; submit when 320 ms of
     * audio have accumulated. A failed submit drops to pure-VAD fallback. */
    private fun streamPushPcm(samples: ShortArray) {
        if (!streamActive) return
        val bb = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) bb.putShort(s)
        streamBatch.write(bb.array())
        streamBatchFrames++
        if (streamBatchFrames >= STREAM_BATCH_FRAMES) {
            val pcm = streamBatch.toByteArray()
            streamBatch.reset()
            streamBatchFrames = 0
            val upd = streamClient.submit(pcm)
            if (upd != null) {
                latestPartial = upd.partial
                latestEndpoint = upd.isEndpoint
            } else {
                streamAvailable = false
                streamActive = false
                println("STREAM submit failed err=${streamClient.lastError} -> pure-VAD fallback")
            }
        }
    }

    /** End the current capture on a firing L1 decision (same turn path as
     * Vad SPEECH_END; the /turn blob protocol is unchanged). */
    private fun endTurnViaStream(decision: StreamDecision, samples: ShortArray) {
        val usedCloud = cloudEndpointActive
        val usedLocal = streamActive
        capturing = false
        preRollRing.clear()
        bargein.reset()
        streamPolicy.onSpeechReset()
        streamActive = false
        cloudEndpointActive = false
        vad.speaking = false
        vad.silentMs = 0
        vad.above = 0
        assemblyStream?.seal()
        val finalText = if (!usedCloud && usedLocal && streamAvailable) streamClient.finish() else null
        if (!usedCloud && usedLocal && finalText == null) streamAvailable = false
        logStreamDecision(decision.name, samples, finalText, if (usedCloud) "assemblyai" else "local")
        dispatchCapturedTurn(finalText)
    }

    private fun dispatchCapturedTurn(finalText: String? = null) {
        val cloud = assemblyStream
        assemblyStream = null
        cloud?.seal()
        if (turnPcm.size() == 0) return
        val pcm = turnPcm.toByteArray()
        turnPcm.reset()
        startTurnProcessing(pcm, finalText, cloud)
    }

    private fun logStreamDecision(
        label: String,
        samples: ShortArray,
        finalText: String? = null,
        source: String = if (cloudEndpointActive) "assemblyai" else "local"
    ) {
        val rms = AdaptiveVad.rms(samples)
        val tail = latestPartial.takeLast(48).replace("\n", " ")
        val avail = if (source == "assemblyai") (assemblyStream?.ready == true) else streamAvailable
        var line = "STREAM decision=$label source=$source rms=${fmtRms(rms)} silence_ms=${streamPolicy.silentMs} " +
                "partial_tail=\"$tail\" endpoint=$latestEndpoint stream_available=$avail"
        if (finalText != null) line += " final=\"${finalText.take(120)}\""
        println(line)
    }

    private fun startTurnProcessing(pcm: ByteArray, finalText: String?, cloud: AssemblyStream?) {
        processingTurn = true
        cancelTurn = false
        activeTurnCloud = cloud
        // Publish THINKING before the worker can reject the capture or finish.
        state = LoopState.THINKING
        Thread {
            try {
                processTurn(pcm, finalText, cloud)
            } catch (e: Exception) {
                println("turn processing error: $e")
                state = LoopState.LISTENING
            } finally {
                if (activeTurnCloud === cloud) activeTurnCloud = null
                processingTurn = false
            }
        }.apply { isDaemon = true; start() }
    }

    private fun processTurn(pcm: ByteArray, finalText: String?, cloud: AssemblyStream?) {
        // Pre-ASR marginal-capture gate (pure logic in LoopRunner.kt): reject
        // noise-floor crossings BEFORE any HTTP POST so the offline ASR never
        // fabricates transcripts from marginal audio (see calibration block).
        val frameRms = MarginalCaptureGate.frameRmsFromPcm(pcm, FRAME_BYTES)
        val stats = MarginalCaptureGate.stats(frameRms)
        val cloudFinal = cloud?.final()
        if (cancelTurn) return
        if (MarginalCaptureGate.decideTurn(frameRms, cloudFinal?.transcript ?: finalText, cloudFinal != null) == CaptureGateDecision.REJECTED) {
            println("REJECT_MARGINAL peak=${fmtRms(stats.peak)} " +
                    "ratio=${String.format(Locale.US, "%.3f", stats.ratio)} " +
                    "dur=${stats.durationMs} frames=${stats.frameCount} cloud_final=${cloudFinal != null}")
            state = LoopState.LISTENING
            return
        }
        println("CAPTURE_GATE peak=${fmtRms(stats.peak)} " +
                "ratio=${String.format(Locale.US, "%.3f", stats.ratio)} " +
                "dur=${stats.durationMs} decision=POSTED")
        println("ASR turn source=${if (cloudFinal == null) "local" else "assemblyai-streaming"}")
        val wav = pcmToWav(pcm, cloudFinal?.ticket)
        val resp = postTurn(wav) ?: run {
            state = LoopState.LISTENING
            return
        }
        if (cancelTurn) {
            state = LoopState.LISTENING
            return
        }
        val (rate, audio) = try {
            parseReplyWav(resp)
        } catch (e: IllegalArgumentException) {
            println("TURN invalid WAV: ${e.message}")
            state = LoopState.LISTENING
            return
        }
        if (cancelTurn) {
            state = LoopState.LISTENING
            return
        }
        if (audio.isNotEmpty()) {
            replyPcm = audio
            replyText = ""
            replyRate = rate
            replyTotalMs = audio.size.toLong() * 1000L / (2 * rate)
            replyPlayedMs = 0L
            bargein.reset()
            ensurePlaybackTrack(replyRate)
            playbackOnset.reset()
            playbackPreRoll.clear()
            state = LoopState.SPEAKING
            playFrom(0L)
        } else {
            state = LoopState.LISTENING
        }
    }

    private fun handleThinking(samples: ShortArray) {
        if (!capturing) {
            preRollRing.push(samples)
        }
        val rms = AdaptiveVad.rms(samples)
        val noise = vad.noise
        val threshold = vad.playbackThreshold()
        // capture during confirmation into side buffer
        when (bargein.feed(vad.frameMs, rms, noise)) {
            BargeinDecision.CUT -> {
                cancelTurn = true
                activeTurnCloud?.cancel()
                if (replyText.isNotEmpty() && replyTotalMs > 0) {
                    val ratio = replyPlayedMs.toDouble() / replyTotalMs.toDouble()
                    val kept = truncatePlayedText(replyText, ratio)
                    history.add(Pair("", kept))
                }
                replyText = ""
                replyTotalMs = 0
                replyPlayedMs = 0
                // seed turnPcm with buffered speech so utterance becomes next turn
                turnPcm.reset()
                assemblyStream?.cancel()
                assemblyStream = AssemblyStream()
                for (f in preRollRing.preRollFrames()) appendPcm(f)
                if (sideBuffer.sizeBytes() > 0) appendPcm(sideBuffer.seed())
                else preRollRing.clear()
                sideBuffer.discard()
                sideBufferActive = false
                capturing = true
                vad.speaking = true
                vad.silentMs = 0
                preRollRing.clear()
                bargein.reset()
                streamStart(emptyList(), null)
                state = LoopState.LISTENING
                println("thinking barge-in CUT threshold=${fmtLevel(threshold)}")
            }
            BargeinDecision.PAUSE -> {
                if (!sideBufferActive) {
                    sideBuffer.discard()
                    sideBufferActive = true
                }
                appendToSideBuffer(samples)
            }
            BargeinDecision.RESUME -> {
                sideBuffer.discard()
                sideBufferActive = false
            }
            BargeinDecision.IGNORE -> {}
        }
    }

    private fun handleSpeaking(samples: ShortArray) {
        playbackPreRoll.push(samples)
        val rms = AdaptiveVad.rms(samples)
        val noise = vad.noise
        val threshold = playbackOnset.onsetThreshold(noise)
        val decision = playbackOnset.feed(vad.frameMs, rms, noise)
        val confirm = playbackOnset.loudFrames
        when (decision) {
            BargeinDecision.PAUSE -> {
                // First confirmed loud frame of the playback-aware gate: speech start.
                logPlaybackGateStart(rms, noise, threshold, confirm)
                sideBuffer.discard()
                sideBufferActive = true
                for (frame in playbackPreRoll.preRollFrames()) appendToSideBuffer(frame)
                appendToSideBuffer(samples)
                pausedPlaybackSpeech.reset()
                state = LoopState.PAUSED_SPEAKING
                pausePlayback()
            }
            BargeinDecision.CUT -> cutPlayback()
            BargeinDecision.RESUME -> { }
            BargeinDecision.IGNORE -> logPlaybackGateConfirm(rms, noise, threshold, confirm)
        }
    }

    private fun handlePausedSpeaking(samples: ShortArray) {
        // Keep the capture continuous if a tentative pause resumes and the
        // next playback frame starts another interruption.
        playbackPreRoll.push(samples)
        if (sideBufferActive) appendToSideBuffer(samples)
        val rms = AdaptiveVad.rms(samples)
        val noise = vad.noise
        val decision = pausedPlaybackSpeech.feed(vad.frameMs, rms, noise)
        when (decision) {
            BargeinDecision.CUT -> {
                cutPlayback()
                turnPcm.reset()
                assemblyStream?.cancel()
                assemblyStream = AssemblyStream()
                if (sideBuffer.sizeBytes() > 0) appendPcm(sideBuffer.seed())
                playbackPreRoll.clear()
                sideBuffer.discard()
                sideBufferActive = false
                capturing = true
                speechMs = turnPcm.size() / FRAME_BYTES * vad.frameMs
                vad.speaking = true
                vad.silentMs = 0
                bargein.reset()
                streamStart(emptyList(), null)
            }
            BargeinDecision.RESUME -> {
                sideBuffer.discard()
                sideBufferActive = false
                playbackOnset.reset()
                state = LoopState.SPEAKING
                resumePlayback()
            }
            BargeinDecision.PAUSE, BargeinDecision.IGNORE -> {}
        }
    }

    private fun logPlaybackGateStart(rms: Double, noise: Double, threshold: Double, confirm: Int) {
        println("SPEECH_START playback rms=${fmtRms(rms)} noise=${fmtLevel(noise)} " +
                "threshold=${fmtLevel(threshold)} confirm=$confirm")
    }

    private fun logPlaybackGateConfirm(rms: Double, noise: Double, threshold: Double, confirm: Int) {
        // Log the first increment after a quiet run (confirm==1) and every 10th,
        // so a sustained echo burst does not flood the log.
        if (confirm == 1 || confirm % 10 == 0) {
            println("PLAYBACK_GATE_CONFIRM rms=${fmtRms(rms)} noise=${fmtLevel(noise)} " +
                    "threshold=${fmtLevel(threshold)} confirm=$confirm")
        }
    }

    private fun fmtRms(v: Double): String = String.format(Locale.US, "%.4f", v)
    private fun fmtLevel(v: Double): String = String.format(Locale.US, "%.6f", v)

    private fun pausePlayback() {
        playbackInterrupted = true
        playbackThread?.interrupt()
        audioTrack?.pause()
        val head = audioTrack?.playbackHeadPosition ?: 0
        replyPlayedMs = (playbackBaseMs + (head - playbackBaseHead).toLong() * 1000L / replyRate).coerceIn(0L, replyTotalMs)
        println("playback PAUSED playedMs=$replyPlayedMs")
    }

    private fun resumePlayback() {
        val resumedFrom = replyPlayedMs
        playbackInterrupted = false
        playbackCut = false
        println("playback RESUMED from $resumedFrom")
        playFrom(resumedFrom)
    }

    private fun cutPlayback() {
        playbackCut = true
        playbackInterrupted = true
        playbackThread?.interrupt()
        val head = audioTrack?.playbackHeadPosition ?: 0
        audioTrack?.pause()
        audioTrack?.flush()
        replyPlayedMs = (playbackBaseMs + (head - playbackBaseHead).toLong() * 1000L / replyRate).coerceIn(0L, replyTotalMs)
        val ratio = if (replyTotalMs > 0) replyPlayedMs.toDouble() / replyTotalMs.toDouble() else 0.0
        val kept = truncatePlayedText(replyText, ratio)
        history.add(Pair("", kept))
        println("playback CUT playedMs=$replyPlayedMs kept=\"$kept\"")
        replyText = ""
        replyTotalMs = 0
        replyPlayedMs = 0
        replyPcm = ByteArray(0)
        state = LoopState.LISTENING
    }

    private fun playFrom(offsetMs: Long) {
        playbackInterrupted = false
        playbackCut = false
        val byteOffset = (offsetMs * replyRate / 1000 * 2).toInt().coerceIn(0, replyPcm.size)
        val slice = replyPcm.copyOfRange(byteOffset, replyPcm.size)
        val sliceDurMs = slice.size.toLong() * 1000L / (2 * replyRate)
        playbackBaseOffset = offsetMs
        playbackBaseMs = offsetMs
        // per-reply track reset: flush cumulative head so delta is clean
        try { audioTrack?.pause() } catch (_: Throwable) {}
        try { audioTrack?.flush() } catch (_: Throwable) {}
        try { audioTrack?.play() } catch (_: Throwable) {}
        playbackBaseHead = audioTrack?.playbackHeadPosition ?: 0
        playbackStartWall = SystemClock.elapsedRealtime()
        val start = playbackStartWall
        val t = Thread {
            val worker = Thread.currentThread()
            try {
                var pos = 0
                while (pos < slice.size && !worker.isInterrupted && !playbackInterrupted && !playbackCut) {
                    val chunk = minOf(FRAME_BYTES, slice.size - pos)
                    val written = audioTrack?.write(slice, pos, chunk) ?: AudioTrack.ERROR_INVALID_OPERATION
                    if (worker.isInterrupted || playbackInterrupted || playbackCut) return@Thread
                    if (written <= 0) {
                        println("playback WRITE_FAILED result=$written offset=$pos")
                        cutPlayback()
                        return@Thread
                    }
                    if (splitBluetoothAudio && pos == 0) {
                        println("Bluetooth test routes input=${audioRecord?.routedDevice?.type} output=${audioTrack?.routedDevice?.type}")
                    }
                    pos += written
                }
                // completion clock started before first write; wait remaining + 250 once
                while (!worker.isInterrupted && !playbackInterrupted && !playbackCut &&
                    SystemClock.elapsedRealtime() - start < sliceDurMs + 250) {
                    Thread.sleep(10)
                }
                if (!worker.isInterrupted && !playbackInterrupted && !playbackCut) {
                    history.add(Pair("", replyText))
                    replyText = ""
                    replyTotalMs = 0
                    replyPlayedMs = 0
                    replyPcm = ByteArray(0)
                    try { audioTrack?.pause() } catch (_: Throwable) {}
                    try { audioTrack?.flush() } catch (_: Throwable) {}
                    try { audioTrack?.play() } catch (_: Throwable) {}
                    playbackGuardUntil = SystemClock.elapsedRealtime() + 60
                    state = LoopState.LISTENING
                    println("playback COMPLETE -> listening")
                }
            } catch (e: InterruptedException) {
            }
        }
        t.isDaemon = true
        playbackThread = t
        t.start()
    }

    private fun pcmToWav(pcm: ByteArray, ticket: String?): ByteArray {
        val totalDataLen = pcm.size
        val totalLen = totalDataLen + 36 + if (ticket == null) 0 else 40
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(totalLen)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1)
        header.putShort(1)
        header.putInt(RATE)
        header.putInt(RATE * 2)
        header.putShort(2)
        header.putShort(16)
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(totalDataLen)
        val out = ByteArrayOutputStream(44 + pcm.size)
        out.write(header.array())
        out.write(pcm)
        if (ticket != null) {
            out.write("aaid".toByteArray(Charsets.US_ASCII))
            out.write(byteArrayOf(32, 0, 0, 0))
            out.write(ticket.toByteArray(Charsets.US_ASCII))
        }
        return out.toByteArray()
    }

    private fun parseReplyWav(wav: ByteArray): Pair<Int, ByteArray> {
        fun tag(offset: Int) = String(wav, offset, 4, Charsets.US_ASCII)
        fun le16(offset: Int) = (wav[offset].toInt() and 0xff) or
            ((wav[offset + 1].toInt() and 0xff) shl 8)

        require(wav.size >= 12 && tag(0) == "RIFF" && tag(8) == "WAVE") {
            "missing RIFF/WAVE header"
        }
        val end = wav.size
        require(le32(wav, 4) == end - 8) { "incorrect RIFF size" }
        var rate = 0
        var offset = 12
        while (offset + 8 <= end) {
            val size = le32(wav, offset + 4)
            val start = offset + 8
            require(size >= 0 && size <= end - start) { "invalid chunk size" }
            when (tag(offset)) {
                "fmt " -> {
                    require(size >= 16 && le16(start) == 1 && le16(start + 2) == 1 &&
                        le16(start + 12) == 2 && le16(start + 14) == 16) {
                        "expected mono 16-bit PCM"
                    }
                    rate = le32(wav, start + 4)
                    require(rate in 8000..48000) { "unsupported sample rate" }
                }
                "data" -> {
                    require(rate > 0 && size > 0 && size % 2 == 0) { "invalid PCM data" }
                    return Pair(rate, wav.copyOfRange(start, start + size))
                }
            }
            offset = start + size + (size and 1)
        }
        throw IllegalArgumentException("missing PCM data")
    }

    private fun le32(b: ByteArray, off: Int): Int =
        (b[off].toInt() and 0xff) or
            ((b[off + 1].toInt() and 0xff) shl 8) or
            ((b[off + 2].toInt() and 0xff) shl 16) or
            ((b[off + 3].toInt() and 0xff) shl 24)

    private fun postTurn(wavBytes: ByteArray): ByteArray? {
        val conn = URL(TURN_URL).openConnection() as HttpURLConnection
        val started = SystemClock.elapsedRealtime()
        return try {
            conn.requestMethod = "POST"
            conn.connectTimeout = 2_000
            conn.readTimeout = 15_000
            conn.instanceFollowRedirects = false
            conn.setRequestProperty("Origin", "http://127.0.0.1:18080")
            conn.setRequestProperty("Content-Type", "audio/wav")
            conn.doOutput = true
            conn.setFixedLengthStreamingMode(wavBytes.size)
            conn.outputStream.use { it.write(wavBytes) }
            val code = conn.responseCode
            if (code != HttpURLConnection.HTTP_OK) {
                println("TURN responseCode=$code")
                return null
            }
            val limit = 8 * 1024 * 1024
            conn.inputStream.use { input ->
                val output = ByteArrayOutputStream()
                val buffer = ByteArray(8192)
                while (!cancelTurn) {
                    val count = input.read(buffer)
                    val elapsed = SystemClock.elapsedRealtime() - started
                    if (elapsed > 15_000 || output.size() + count > limit) {
                        println("TURN response exceeded time or size limit")
                        return null
                    }
                    if (count < 0) {
                        println("TURN responseCode=$code elapsedMs=$elapsed bytes=${output.size()}")
                        return output.toByteArray()
                    }
                    output.write(buffer, 0, count)
                }
                null
            }
        } catch (e: java.io.IOException) {
            println("TURN request failed: $e")
            null
        } finally {
            conn.disconnect()
        }
    }
}

/**
 * L1 stream-asr daemon client (Unix socket, line protocol — see
 * stream-asr/STREAM_L1_REPORT.md). Every failure returns null/false so
 * callers fall back to pure-VAD end-pointing; this client never throws.
 * Thread-confined: the capture thread is the only caller, and each method
 * is synchronized defensively.
 */
private class StreamAsrClient(
    private val socketPath: String = "/data/local/tmp/stream-asr/stream.sock"
) {
    private var socket: LocalSocket? = null
    private var reader: BufferedReader? = null

    /** Human-readable reason for the most recent failure ("none" when OK). */
    @Volatile var lastError: String = "none"
        private set

    data class Update(val partial: String, val isEndpoint: Boolean, val decodeMs: Double)

    /** Single connect attempt (background thread only). No retry loop,
     * no Thread.sleep, no backoff. The daemon protocol is persistent, so one
     * connection serves every utterance (RESET per turn). Caller guarantees
     * this is off the turn path. */
    @Synchronized
    fun connectOnce(): Boolean {
        if (socket != null) return true
        return try {
            val s = LocalSocket()
            socket = s
            // One-arg connect ONLY. The two-arg connect(LocalSocketAddress, timeout)
            // throws UnsupportedOperationException directly on this framework
            // (probe stack: UOE at LocalSocket.connect LocalSocket.java:310, no
            // deeper frames — LocalSocketAddress extends java.net.SocketAddress so
            // the (SocketAddress,int) overload is unsupported). Verified 2026-11-30.
            s.connect(
                LocalSocketAddress(socketPath, LocalSocketAddress.Namespace.FILESYSTEM)
            )
            // This device's LocalSocket.setSoTimeout throws. Apply the
            // kernel timeouts through the socket's public file descriptor.
            val timeout = StructTimeval.fromMillis(IO_TIMEOUT_MS)
            Os.setsockoptTimeval(s.fileDescriptor, OsConstants.SOL_SOCKET, OsConstants.SO_RCVTIMEO, timeout)
            Os.setsockoptTimeval(s.fileDescriptor, OsConstants.SOL_SOCKET, OsConstants.SO_SNDTIMEO, timeout)
            reader = BufferedReader(InputStreamReader(s.inputStream, Charsets.UTF_8))
            lastError = "none"
            true
        } catch (t: Throwable) {
            lastError = "${t.javaClass.simpleName}: ${t.message}"
            println("STREAM connect failed path=$socketPath err=$lastError")
            close()
            false
        }
    }

    @Synchronized
    fun reset(): Boolean {
        return try {
            val ack = sendLine("RESET")
            if (ack == "R") {
                lastError = "none"
                true
            } else {
                lastError = "RESET ack mismatch ack=${ack?.take(80)}"
                println("STREAM reset failed path=$socketPath err=$lastError -> pure-VAD fallback")
                close()
                false
            }
        } catch (t: Throwable) {
            lastError = "${t.javaClass.simpleName}: ${t.message}"
            println("STREAM reset failed path=$socketPath err=$lastError -> pure-VAD fallback")
            close()
            false
        }
    }

    @Synchronized
    fun submit(pcm: ByteArray): Update? {
        if (socket == null) return null
        return try {
            val out = socket!!.outputStream
            out.write("AUDIO ${pcm.size}\n".toByteArray(Charsets.US_ASCII))
            out.write(pcm)
            out.flush()
            val line = reader!!.readLine() ?: return null.also { close() }
            parseUpdateLine(line).also { if (it == null) close() }
        } catch (t: Throwable) {
            lastError = "${t.javaClass.simpleName}: ${t.message}"
            close()
            null
        }
    }

    /** InputFinished-style end: returns the final transcript (log-only). */
    @Synchronized
    fun finish(): String? {
        if (socket == null) return null
        return try {
            val line = sendLine("FINISH")
            val text = line?.let { parseFinalLine(it) }
            if (text == null) close()
            text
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
        reader = null
    }

    private fun sendLine(cmd: String): String? {
        val out = socket!!.outputStream
        out.write((cmd + "\n").toByteArray(Charsets.US_ASCII))
        out.flush()
        return reader!!.readLine()
    }

    companion object {
        private const val IO_TIMEOUT_MS = 250L

        // "P ep=<0|1> dms=<float> partial=<text>"
        fun parseUpdateLine(line: String): Update? {
            if (!line.startsWith("P ")) return null
            val ep = line.substringAfter("ep=", "").substringBefore(' ').toIntOrNull() ?: return null
            val dms = line.substringAfter("dms=", "").substringBefore(' ').toDoubleOrNull() ?: return null
            val partial = line.substringAfter("partial=")
            return Update(partial, ep == 1, dms)
        }

        // "F dms=<float> ep=<0|1> final=<text>"
        fun parseFinalLine(line: String): String? {
            if (!line.startsWith("F ")) return null
            return line.substringAfter("final=")
        }
    }
}
