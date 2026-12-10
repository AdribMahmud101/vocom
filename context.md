# Vocom voice runtime config & handoff

Updated 2026-12-11. Project root `/home/adrib/vocom` (GitHub: `AdribMahmud101/vocom`). Goal is a production-grade, full-duplex voice agent with portable clients handling mic capture, playback, and device-side echo cancellation.

## Device and active pipeline

- ADB serial `eb3cea7b` over USB (OnePlus 11 CPH2447, Android 16, rooted headless). The live audio runner uses native Android `app_process` as UID 2000 for mic attribution; other voice services run as root.
- Android `AudioRecord` (AEC + NS) → Kotlin `AdaptiveVad` (`speechFloor=0.022`, `silenceThreshold=0.012`, `PreRollRing(16)` = 300 ms) + barge-in gate → Rust `assemblyai-stream` (`stream-asr/assemblyai/`) over Unix socket → AssemblyAI `assemblyai-stt-3-7-realtime-agent` WebSocket (`rustls` with TLS session cache + 3× soft-limiting mic gain boost) → local Edge `/turn` (`127.0.0.1:18080`) → Pocket LLM (`llama-server` on `127.0.0.1:18081`) → Paradee TTS daemon → Android `AudioTrack`.
- AssemblyAI streams live punctuated partials (`P <ep> <text>`) and final tickets (`F <ticket> <text>`) back to `AssemblyStream.kt`, driving `StreamingEndpointPolicy` (`softSilenceMs=700`, `hardSilenceMs=1400`) on both idle speech and barge-in cuts. One-use SHA-256 tickets carry the transcript through Edge, with warm local Parakeet ASR as offline fallback.
- Pocket checkpoint `/data/local/pocket/snap/MNN-Pocket-0.3B-Instruct-Q8_0.gguf` runs via `llama-server` on loopback port `18081`.

## Code and operations

| Area | Repo source | Device |
| --- | --- | --- |
| Voice capture, playback, barge-in, cloud IPC | `vocom-native/android-runner/` | `/data/local/tmp/vocom-edge/kotlin-loop.sh` and `android-runner.dex` |
| AssemblyAI Rust bridge and local streaming ASR | `stream-asr/assemblyai/`, `stream-asr/src/` | Root bridge `assemblyai-stream` (1.5 MB stripped Rust ELF). Sockets and logs under `/data/local/tmp/stream-asr/`. |
| Edge and ASR shim | `edge/`, `warm-daemons/shims/vocom-asr` | `/data/local/tmp/vocom-edge/`. Warm ASR and Paradee daemons under `/data/local/tmp/warm-daemons/` and `/data/local/tmp/paradee-tts/`. |
| Boot supervisor | `sbc/98-vocom-voice.sh` | `/data/adb/service.d/98-vocom-voice.sh` |

- Live host logs: `http://127.0.0.1:18765/`. Device logs: `/data/local/tmp/vocom-edge/kotlin-loop.log`, `/data/local/tmp/vocom-edge.log`, `/data/local/tmp/stream-asr/assemblyai-stream.log`.
- Build runner: `vocom-native/android-runner/build.sh`.
- Build AssemblyAI Rust bridge: `stream-asr/assemblyai/build.sh` (with `ANDROID_NDK_HOME` or `CC` set).

## Verified status

- Rust `assemblyai-stream` (3/3 + soft-limiter unit tests passed; 1.5 MB stripped arm64 binary) verified live on `eb3cea7b`: continuous punctuated partials (`P 0`), `ForceEndpoint` finalization in 301–374 ms, and `turn_order` deduplication with partial fallback.
- Tuned VAD (`speechFloor=0.022`, `silenceThreshold=0.012`), 300 ms idle pre-roll, `softSilenceMs=700`/`hardSilenceMs=1400`, and soft-limiting 3× mic gain boost deployed to fix quiet-mic misses, first-word clipping, and premature mid-sentence cutoffs.
- Kotlin unit tests (`LoopRunnerTest`) passed.
