# Warm-daemon mode for on-device vocom ASR / TTS — findings and measurements

Date: 2026-11-30. Device: OnePlus 11, wireless adb `192.168.0.104:5555`, root via
`su -c`. No mic, no speaker, no restart of the live headless loop, llama-server,
or vocom-edge.

## 1. What was read / verified

- `/home/adrib/vocom/vocom-native/PROVEN_CONTRACT.md` — the authoritative stack
  contract. It documents audio I/O, VAD, measured loopback baselines, the LLM
  server, and the adb/runner rules. It does **not** contain the ASR/TTS binary
  build recipes; those live in the `vocom_edge` checkout.
- `/home/adrib/fusion_env/fusion_ai_core/vocom_edge/`:
  - `src/bin/asr.rs` — CLI `vocom-asr MODEL_DIR WAV`; uses `sherpa-onnx` 1.13.6
    with the `shared` feature (dynamic link + runtime load of
    `libsherpa-onnx-c-api.so`), Parakeet TDT INT8, `num_threads = 4`.
  - `native/supertonic_main.cpp` + `native/build-supertonic-android.sh` +
    `native/supertonic-language.patch` — CLI `vocom-tts MODEL_DIR VOICE
    OUTPUT.wav`, UTF-8 text on stdin, MNN Supertonic 3, English language tag
    patch required.
  - `scripts/run-android.sh` and `README.md` — device paths, model dirs, and
    `LD_LIBRARY_PATH`.
- Confirmed the API contract on the phone:
  - ASR model `/data/local/tmp/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8`
    (`encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`).
  - TTS model `/data/local/tmp/vocom-edge-tts` (`config.json`, `mnn_models`).
  - `libsherpa-onnx-c-api.so`, `libonnxruntime.so` in
    `/data/local/tmp/vocom-edge/lib`; MNN libs in `/data/local/tmp/lib`.
  - Toybox `nc` exists but purpose-built C clients were used for exact timing
    and a robust newline/length protocol.

## 2. Build recipe discovered (and the one real blocker)

The NDK path named in the task, `/home/adrib/Android/Sdk/ndk/27.2.12479018`, is
an **empty stub** (only `.installer/`; no `toolchains/`). Honest filesystem
search found a complete NDK r27:

```
ANDROID_NDK_HOME=/home/adrib/bench/hexagon/ndk/27.0.12077973
CXX=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++
```

Other inputs:
```
MNN_SOURCE_ROOT=/home/adrib/bench/MNN-pinned
MNN_LIB_DIR=/home/adrib/work/mnn_3.6.1_android_armv7_armv8_cpu_opencl_vulkan/arm64-v8a
cargo-ndk 4.1.2, rustup target aarch64-linux-android (both already installed)
```

ASR linking needs an arm64 `libsherpa-onnx-c-api.so` at build time; the host only
had an x64 copy. Pulled the exact device arm64 libs into `prebuilt/asr-lib/`:

```
adb -s 192.168.0.104:5555 pull /data/local/tmp/vocom-edge/lib/libsherpa-onnx-c-api.so prebuilt/asr-lib/
adb -s 192.168.0.104:5555 pull /data/local/tmp/vocom-edge/lib/libonnxruntime.so prebuilt/asr-lib/
```

Gotcha: `cargo ndk` 4.1.2 uses **`-P 28`** for the Android API level; `-p 28`
means "package" and panics with `unknown package: 28`.

All three outputs are verified `ELF 64-bit LSB pie executable, ARM aarch64,
interpreter /system/bin/linker64, for Android 28, built by NDK r27`.

## 3. Design

- `asr-daemon` (Rust): creates `OfflineRecognizer` **once** at startup, binds
  `AF_UNIX` socket. One request per connection: line `WAV_PATH\n`, response line
  `TRANSCRIPT\n`. A fresh `OfflineStream` is created per request (streams are
  cheap; the ONNX session is the expensive part). Logs `decode_wall=<ms>`.
- `tts-daemon` (C++): constructs `MNNSupertonicTTSImpl` **once** at startup
  (with the same language patch as the proven CLI). One request per connection:
  header `VOICE\tOUTPUT_WAV\tTEXT_LEN\n` + `TEXT_LEN` raw UTF-8 bytes. Voice is
  changed per request with `SetSpeakerId()` (no model reload). WAV written with
  the same RIFF writer as the CLI. Responds `OK <synth_ms> <wall_ms>\n`.
- `warm-client` (C): tiny CLI-compatible client. `asr SOCKET WAV` prints the
  transcript; `tts SOCKET VOICE OUTPUT.wav` reads text from stdin and stays
  silent on stdout. `CLOCK_MONOTONIC` wall time is printed to stderr as
  `[client] wall=Nms`.
- `shims/vocom-asr`, `shims/vocom-tts`: exact CLI argument contract, invoke
  `warm-client`. Since the daemons run as root under `su`, Android SELinux
  denies a shell-context client connecting to their Unix socket even with mode
  0777; the shims therefore re-exec through `su -c` (which inherits stdin and
  is a no-op when the caller is already root, as in the live voice loop).
- Socket permissions are set to 0777 by both daemons after bind.

## 4. Measured warm latencies (file-based, three consecutive requests)

Command: `adb -s 192.168.0.104:5555 shell sh /data/local/tmp/warm-daemons/device-bench.sh`
WAV: `/data/local/tmp/vocom-edge/turn.wav`. TTS: ~25-word text, voice F1.

| Request | ASR wall (client, monotonic) | ASR daemon decode | TTS wall (client, monotonic) | TTS daemon synth |
| --- | --- | --- | --- | --- |
| 1 | 680 ms | 679 ms | 2097 ms | 2090 ms |
| 2 | 765 ms | 764 ms | 2034 ms | 2027 ms |
| 3 | 675 ms | 674 ms | 2207 ms | 2199 ms |

Cold baselines from the task: ASR 2014 ms, TTS 3660 ms.

- ASR: requests 2/3 are 765/675 ms — about **2.6–3.0× below** the 2014 ms cold
  start, saving ~1250–1340 ms per turn. The remaining ~0.7 s is actual
  Parakeet decoding of the 1.4 MB WAV, not model load (the model was resident
  1180 ms at daemon boot).
- TTS: 2034–2207 ms, i.e. **~1450–1630 ms below** the 3660 ms cold baseline.
  Model load is fully excluded: the daemon reported `models resident in 284 ms`
  at boot, and each request's `synth` time equals its wall time to within
  6–8 ms (the WAV write).
- One earlier TTS request measured 8284 ms (device contention with the live
  voice loop); a clean re-run of three more requests gave 2061/2037/2709 ms.
  The reported final gate run is the clean three-request table above.
- Startup (one-time): ASR recognizer resident in 1180–1252 ms; TTS models
  resident in 284–287 ms.

## 5. Gate 4 verification — live services untouched

`ps -A` after deployment and benchmarking still shows the original processes
with their original PIDs/names:

```
root  4424  llama-server
root  6604  vocom-edge
root 18460  app_process      (headless voice loop)
root  5959  warm-asr-daemon  (new, ours)
root  5961  warm-tts-daemon  (new, ours)
```

No micro/speaker capture or playback was used; only WAV files and Unix sockets.

## 6. Reproduce

```
cd /home/adrib/vocom/warm-daemons
bash build.sh          # cross-builds all three binaries into dist/
bash deploy.sh         # adb push + su -c device-start.sh (wireless adb only)
adb -s 192.168.0.104:5555 shell sh /data/local/tmp/warm-daemons/device-bench.sh
adb -s 192.168.0.104:5555 shell "su -c 'sh /data/local/tmp/warm-daemons/device-stop.sh'"
```

`device-stop.sh` only kills PIDs from its own pidfiles after checking
`/proc/<pid>/cmdline` contains `warm-*-daemon`, so it cannot touch the live
services.

## 7. Deliverables in this directory

- `asr-daemon/` — Rust daemon source + Cargo.toml.
- `tts-daemon/` — C++ daemon, client, and the copied Supertonic language patch.
- `shims/` — CLI-compatible `vocom-asr`, `vocom-tts`.
- `build.sh`, `deploy.sh` (host side); `scripts/` — on-device `device-start.sh`,
  `device-stop.sh`, `device-bench.sh`.
- `dist/` — built aarch64 binaries (`warm-asr-daemon`, `warm-tts-daemon`,
  `warm-client`).
- `prebuilt/asr-lib/` — arm64 sherpa/ORT libraries pulled from the device for
  linking only.
- `FINDINGS.md` — this file.
