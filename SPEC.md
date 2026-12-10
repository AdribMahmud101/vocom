# Vocom Native SDK — Architecture Spec

**Status:** v0.1 — implemented as the P0 scaffold in `vocom-native/`
**Owner:** supervisor session, Nov 2026
**Source requirements:** user directive (engines MNN/sherpa-onnx/llama.cpp; portable speech-core-style core; Linux + Android, Android first; AEC mechanical+neural; full duplex; barge-in) + `~/Documents/One Fusion Lab/Vocom (Voice Agent)/Basic Feature Requirements.md` (sub-800 ms voice-to-voice, <150 ms total barge-in budget, context preservation on interruptions, idempotent/cancellable tool calls).

## 1. Existing assets (what we keep, what we replace)

| Asset | Path | Disposition |
|---|---|---|
| C ABI `vocom_sdk.h` v0.3 (opaque ctx, JSON VoiceConfig in, VoiceEvent out, panic containment) | `vocom/sdk/include/vocom_sdk.h` | **KEEP unchanged** — the native runtime slots under it |
| Remote audio transport | `vocom-native/livekit-bridge` and `vocom-native/livekit-client` | Native WebRTC client and Rust media bridge |
| Turn server + engine bins (vocom-edge, vocom-asr/llm/tts) | `fusion_env/fusion_ai_core/vocom_edge` (deployed at `/data/local/tmp/vocom-edge/`) | **KEEP as a host** — becomes a consumer of the new core |
| Proven headless audio loop (Java, app_process) | `/tmp/opencode/HeadlessVoice.java` → deployed `headlessvoice.dex` + `headless-voice.sh` | **Audio-layer contract source** — every constant in this spec was validated on-device through it |
| Parakeet 110M int8 (ASR) | `/data/local/tmp/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8` | engine backend |
| Ling-3.0-tiny Q4_0 (LLM, 7.89B MoE / ~1.3B active) | `/data/local/snap/Ling-3.0-tiny-Q4_0.gguf`, llama-server v0.8 build on port 18081 | engine backend |
| Supertonic v3 (TTS, 44.1 kHz, voice F1 user-confirmed) | `/data/local/tmp/models/supertonic_v3` | engine backend; note wrapper hardcodes `<en>` (patch exists: `vocom_edge/supertonic-language.patch`) |

Measured facts the design must honor (SD 8 Gen 2, OnePlus 11 headless):
- LLM server: **24.1 t/s decode, 50.7 t/s prefill** (`-ngl 0 -t 4`, must launch from `/data/local/snap`); first partial token **583 ms** (older bench).
- Audio: 44.1 kHz mono; ambient RMS **0.016**, speech **0.15**, speaker echo at mic **0.144** (no AEC), full-scale replies peak 0.61–0.75 FS.
- Non-streaming full turn today: **~7.6 s** (`POST /turn` 200) — the baseline the streaming pipeline must beat to hit sub-800 ms.

## 2. Target architecture

```
Hosts        vocom-edge HTTP server · Android JNI audio service · CLI
             ─────────── vocom_sdk.h C ABI (JSON config/events) ───────────
Portable     vocom-core (Rust, ZERO dependencies): state machine · frame bus
core           adaptive VAD · turn capture · barge-in semantics · CancelToken
               · played-text history truncation
             ── traits: Vad · Asr · Llm · Tts · EchoCanceller · AudioHost ──
Backends     vocom-aec    : Platform (Android HW) · AEC3 SW · Neural (ONNX slot)
             vocom-engines: sherpa-onnx Parakeet · llama.cpp server · MNN Supertonic
             vocom-audio  : Android AudioRecord/AudioTrack (JNI) · Linux cpal
```

**Dependency rule (speech-core pattern, inverted):** `vocom-core` depends on nothing. Engines, AEC, audio hosts implement core traits. The C ABI never changes shape; JSON mapping stays in the `voice-sdk` crate.

State machine (full duplex: **capture never stops**; Speaking means the agent holds the floor, not that the mic is off):

```
Idle → Listening ⇄ (Speaking ⇄ PausedSpeaking)
              \→ Thinking → Speaking → (on_reply_finished → Listening)
```

## 3. Feature → mechanism → acceptance gate

### 3.1 Full duplex
AudioRecord runs continuously through playback; the AEC output feeds the VAD, which stays hot in `Speaking`. Gate **P2**: 30-min device soak with speaker replies, **zero self-triggered turns** (the old loop self-triggered in <1 s without AEC; echo baseline 0.144 RMS).

### 3.2 AEC matrix (mechanical + neural, low-end covered)
1. **Android platform AEC** — `AcousticEchoCanceler.create(audioSession)` + `NoiseSuppressor`, HW-offloaded in the audio HAL/DSP on SD 8 Gen 2, reference alignment handled by the DSP, zero CPU. First choice on Android. Gate **P1**: `isAvailable()==true` and loopback echo-RMS collapse: **avg ≤ 0.02 vs 0.144 baseline**.
2. **Software AEC3** — `webrtc-audio-processing` crate, sample-aligned playback reference. Default on Linux and on any device without HW AEC. Gate **P5**.
3. **Neural AEC** — ONNX/MNN model slot (DeepFilterNet-class or LocalVQE-class) for low-end devices where AEC3 is too heavy. Research slot, **P6+**.

### 3.3 Barge-in (<150 ms budget) — brisvox semantics, speech-core defenses
Two stages, deliberately split:
- **Mechanical stop ≤ 100 ms:** first confirmed over-threshold frame during playback → `Event::FlushPlayback` → host does `AudioTrack.pause()+flush()`. At 20 ms frames + 3-frame confirmation ≈ 60–80 ms detect + flush ≈ **<150 ms onset→silence**. We do NOT adopt speech-core's 1.0 s confirmation for stopping audio.
- **Semantic decision ≤ 400 ms:** playback paused; loud speech persisting ≥ `confirm_ms` (350) → **Cut** (abort LLM via CancelToken, drop TTS queue, truncate assistant history to played text, go `Listening`); quiet within `resume_window_ms` (400) → **Resume** from interruption point (backchannel: cough, "mm"). Gate **P3**: measured onset→silence on device; 20 scripted interruptions, 0 lost contexts.
- **Context preservation:** assistant side of history is truncated to what was actually heard (`truncate_played_text`) — the canonical rule: state reflects reality.
- **Transcript echo guard:** post-AEC VAD only; ASR on a barge-in cut discards in-flight turn text older than the interruption (P4 refinement).

### 3.4 Turn-taking
Adaptive VAD ported 1:1 from the proven loop: speech threshold `max(0.045, noise×5)`, 3-frame confirm, min speech 170 ms, silence 700 ms, max 15 s, pre-roll 80 ms (P2), noise floor clamp 0.002–0.03, init 0.02 (kills startup false-triggers), quiet-gate re-arm after resume. Optional Smart-Turn-class end-of-turn classifier = `Vad` trait seam (P6).

### 3.5 Latency budget (sub-800 ms voice-to-voice)
| Stage | Budget | How |
|---|---|---|
| End-of-turn detect | 300–500 ms | `silence_ms` tunable; Smart-Turn classifier later |
| ASR finalize | ≤ 200 ms | streaming partials (sherpa-onnx online) |
| LLM first token | ~583 ms measured / target ≤ 300 ms | token streaming over the 18081 server |
| First TTS audio | ≤ 150 ms | first-sentence chunked synthesis |

Streaming everywhere is mandatory; today's 7.6 s full-file turn is the non-streaming baseline. Gate **P4**: p50 voice-to-voice measured on device.

### 3.6 Idempotent + cancellable tool calls
`CancelToken` threaded through LLM, TTS, and tool execution; every tool call idempotent (safe retry) and cancellable mid-flight; interrupted calls leave usable state. **P6**.

## 4. Data contracts
- `Frame { AudioIn, AudioOut, Control }` — Control on a **priority channel** (control always beats audio).
- `Event { StateChanged, TurnEnded{speech_ms}, ReplyStarted{rate}, ReplyChunk, ReplyFinished, FlushPlayback, ResumePlayback, InterruptionConfirmed{kept}, InterruptionRecovered, Error }` — mirrors the VoiceEvent JSON tags behind `vocom_sdk.h`.
- Config additions are ABI-additive (minor bump): `audio: {rate: 44100, frame_ms: 20}`, `aec: {mode: platform|sw|neural|off}`, turn/barge-in blocks.

## 5. Process model (Android)
1. **Audio thread** (Java service, proven): AudioRecord 44.1k mono 20 ms frames (platform AEC attached) → JNI → pipeline; AudioTrack playback with **full-duration wait before stop()** (write only queues — the bug that ate replies); playback clock (`played_ms`) reported for truncation math; `flush_playback()` inside the 150 ms budget.
2. **Pipeline actor** (Rust): consumes frames, emits events; single-threaded, lock-free handoff.
3. **Engine executors**: llama.cpp HTTP async; ASR/TTS blocking on a small pool; CancelToken everywhere.

## 6. Phases and acceptance gates
| Phase | Deliverable | Gate (real hardware, not review) |
|---|---|---|
| **P0** (this scaffold) | crates + state machine + smoke example | `cargo check --workspace` 0; `cargo run --example minimal` PASS; `cargo test -p vocom-core` 0 |
| P1 | Android AEC probe via HeadlessVoice.java + `AcousticEchoCanceler` | loopback echo avg RMS ≤ 0.02 (vs 0.144) |
| P2 | continuous-capture loop on device | 30-min soak, replies played, 0 self-turns |
| P3 | barge-in mechanical + semantics on device | onset→silence < 150 ms measured; 20 scripted interruptions, 0 lost contexts |
| P4 | streaming engines wired into core (sherpa online ASR, llama.cpp token stream, Supertonic first-chunk) | p50 voice-to-voice ≤ 800 ms |
| P5 | SW AEC3 + Linux host (cpal) | same P2/P3 gates on desktop |
| P6 | native runtime behind the `voice-sdk` C ABI, tool-call protocol | 24–48 h headless soak on phone |

## 7. Scaffold layout
```
vocom-native/
├── Cargo.toml            # workspace + root example package
├── crates/vocom-core/    # portable orchestration (zero deps)
│   └── src/{frames,traits,turn,bargein,pipeline,error}.rs
├── crates/vocom-aec/     # Platform / AEC3-SW / Neural stubs
├── crates/vocom-audio/   # host trait + stub (Android JNI + cpal documented contracts)
├── crates/vocom-engines/ # SherpaParakeet / LlamaServer / SupertonicMnn bindings
└── examples/minimal.rs   # P0 smoke gate
```

## 8. Risks and decisions
- HW AEC availability varies per device → SW AEC3 **must** ship (fallback matrix is mandatory, not optional).
- llama.cpp over HTTP adds loopback cost; acceptable now (24 t/s stable, measured), in-process binding P6+.
- Supertonic hardcodes `<en>`; multilingual needs the existing wrapper patch.
- The remote media path uses the native Android LiveKit SDK and the Rust LiveKit media SDK.
- speech-core's 1.0 s barge-in default rejected: **pause fast (≤100 ms), decide slow (≤400 ms)**.
