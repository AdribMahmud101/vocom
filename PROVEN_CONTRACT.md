# Proven on-device audio contract

Tech stack rule (user directive, 2026-11-30): keep the stack frontier — Android app-layer /
platform-API code is written in **Kotlin (2.x)**, never legacy Java. The SDK core itself is
Rust + C ABI. The compile/dex recipes below were proven with javac; the Kotlin equivalent is
`kotlinc File.kt -d <out>` (same class output) followed by the identical d8 step, dexing the
Kotlin classes plus kotlin-stdlib.jar together, and running via an `object Main { @JvmStatic
fun main }` entry point for a stable class name.

Source: HeadlessVoice.java (verified live on OnePlus 11 / SD 8 Gen 2, Android 16 / SDK 36,
device `eb3cea7b`, Nov 2026). The original Java source was lost in a host `/tmp` wipe; this
file is the authoritative record of the measured, verified facts any reimplementation must
preserve. Device-side artifacts that survive: `/data/local/tmp/vocom-edge/headlessvoice.dex`,
`headless-voice.sh`, `/data/local/tmp/vocom-edge-tts/test.wav`,
`/data/local/tmp/vocom-edge/voice-F1.wav`.

## Audio I/O
- Mic: AudioRecord 44100 Hz, CHANNEL_IN_MONO, ENCODING_PCM_16BIT. minBuf 3584, use 7056. 20 ms frame = 882 samples.
- Capture NEVER stops during playback (full-duplex requirement; the far-end/reference signal is available at the same session).
- Speaker: AudioTrack MODE_STREAM, USAGE_MEDIA / CONTENT_TYPE_SPEECH. `write()` only QUEUES PCM — a play routine must sleep `durMs + 250` ms (`durMs = dataLen * 1000 / (2 * rate)`) before reporting completion. Forgetting this truncated multi-second replies to ~70 ms (verified bug).
- Barge-in mechanical stop: `pause()` + `flush()` the AudioTrack immediately on confirmed interruption (target ≤100 ms), never write-and-wait through it.
- STREAM_MUSIC must be set to max at init: `cmd media_session volume --stream 3 --get` → range 0..160 on this device; set 160.
- Platform AEC (P1): `AcousticEchoCanceler.create(audioSessionId)` + `NoiseSuppressor.create(audioSessionId)`, guarded by `isAvailable()`.

## VAD (adaptive — ported into vocom-core TurnConfig; do not change)
- init noise = 0.02; noise floor clamp 0.002–0.03.
- Speech threshold `max(0.045, noise*5)`, 3 consecutive 20 ms frames to confirm (prevents speaker-tail self-triggers).
- Silence threshold `max(0.02, noise*3)` sustained 700 ms to end speech; min speech 170 ms; max 15 s; 80 ms pre-roll.
- After a reply: quiet-gate re-arm — mic RMS below the silence threshold for 700 ms before listening again (fixed self-answer loop).

## Measured baselines (loopback = speaker playing while mic records)
- Ambient: avgRms 0.0164 / peak 0.0532.
- No-AEC loopback: avgRms 0.1439 / peak 0.4175 — loud echo, self-triggers VAD.
- P1 gate for platform AEC: loopback avgRms ≤ 0.02 with AEC attached, `isAvailable() == true`.

## LLM
- llama.cpp server build 12023 / f3586e66b, binary `/data/local/llama-v0.8-bin-backup/llama-server`, MUST be launched from `/data/local/snap` (HTP session fails otherwise), model `Ling-3.0-tiny-Q4_0.gguf`, optimal flags `-ngl 0 -t 4`, port 18081, alias `ling`, `--parallel 4 --kv-unified --jinja`.
- Measured 24.1 t/s decode, 50.7 t/s prefill; first partial token ~583 ms (older bench log).

## Android runner (no display — panel physically removed; headless by design)
- Run Java: `su -c 'CLASSPATH=/path/classes.dex app_process /system/bin com.vocom.ClassName'`
- Compile on host: `javac -nowarn -classpath $HOME/Android/Sdk/platforms/android-36/android.jar -source 8 -target 8 -d <out> File.java`
- Dex ALL classes including inner classes: `$HOME/Android/Sdk/build-tools/36.0.0/d8 --min-api 24 --lib $HOME/Android/Sdk/platforms/android-36/android.jar --output <out> $(find <out>/com -name '*.class')`
- Push: `adb -s eb3cea7b push <out>/classes.dex /data/local/tmp/vocom-edge/`
- Detached device commands need `</dev/null`; the process shows as `app_process` in `ps`.
- Never wake/display anything; daemons survive sleep (`95-headless.sh` by design).
- adb gotcha: `pkill -f` patterns can match your own shell — use bracket trick `patter[n]`.

## P1 AEC probe result (2026-11-30, gate FAIL -> architecture change)
- AudioSource.MIC + AcousticEchoCanceler: created+enabled+hasControl=true, echo UNCHANGED (avgRms 0.151 vs 0.153 no-AEC; no-AEC matches documented ~0.144 baseline). Platform AEC does NOT cancel on MIC source (no far-end reference on SD 8 Gen 2).
- AudioSource.VOICE_COMMUNICATION (same effects enabled): avgRms 0.00997 < 0.02 gate -> PASS. Peak 0.448 only from start-of-capture transient; metric is avg.
- DECISION: Android capture source = VOICE_COMMUNICATION; route far-end playback as USAGE_VOICE_COMMUNICATION so the HAL connects the reference. MIC-source AEC is dead on this device.
- Quirks: effects attach DISABLED by default (always setEnabled(true)); app_process lingers after Kotlin main (exitProcess(0)); kotlinc needs -classpath android.jar; ambient baseline drifts 0.017-0.041 across runs, loopback stable ~0.15.
- Artifacts: probes/HeadlessVoiceAec.kt (Kotlin 2.4.21), probes/P1_AEC_PROBE_RESULT.md, probes/P1_AEC_PROBE_RAW.txt.
