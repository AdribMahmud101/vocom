# Vocom

Low-latency, full-duplex voice agent runtime and Android headless audio stack written in Rust and Kotlin.

## Pipeline

```
Android AudioRecord (AEC + NS)
  → Kotlin Adaptive VAD, 300 ms Pre-Roll, & Barge-In Gate (vocom-native/android-runner)
  → AssemblyAI STT-3.7 Realtime Agent Bridge in Rust (stream-asr/assemblyai)
      ├─ Live punctuated partials + end-of-turn → StreamingEndpointPolicy
      └─ One-use SHA-256 bound transcript ticket → Edge /turn (with warm local Parakeet fallback)
  → Local Edge /turn Server (edge/) → Pocket LLM (llama-server)
  → Paradee TTS Daemon (paradee-tts/)
  → Android AudioTrack (with live barge-in pause/cut/resume)
```

## Repository Layout

| Directory | Purpose |
| --- | --- |
| `vocom-native/` | Native Rust audio core + headless Android `app_process` Kotlin runner (`android-runner/`) with VAD, barge-in, pre-roll, and cloud streaming client |
| `stream-asr/assemblyai/` | Pure-Rust (`tokio` + `tokio-tungstenite` + `rustls`) AssemblyAI v3 streaming WebSocket bridge, 44.1→16 kHz resampler, soft-limiting mic gain boost, and SHA-256 ticket consumer |
| `stream-asr/` | Local streaming ASR daemon (`sherpa-onnx`) for offline fallback |
| `edge/` | Local HTTP `/turn` edge orchestrator (`vocom-edge`) and LLM client |
| `paradee-tts/` | Warm local Paradee ONNX TTS daemon and G2P tools |
| `warm-daemons/` | Warm local ASR/TTS daemons and CLI shims (`vocom-asr`, `vocom-tts`) |
| `sbc/` | Boot supervisor script (`98-vocom-voice.sh`) |
| `SPEC.md` | Native runtime contract and architecture specification |
| `context.md` | Current device deployment and verified runtime configuration |

## Building

### Android Kotlin Runner
```bash
cd vocom-native/android-runner
./build.sh
```

### AssemblyAI Streaming Bridge (Rust → Android arm64)
```bash
cd stream-asr/assemblyai
cargo test
ANDROID_NDK_HOME=/path/to/android-ndk ./build.sh
```
(Alternatively set `CC=/path/to/aarch64-linux-android28-clang`.)

### Secrets
Place your AssemblyAI API key on-device at `/data/adb/vocom-secrets/assemblyai.key` (`0600`, never committed to git).
