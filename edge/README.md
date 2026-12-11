# Vocom Edge

This directory contains the Vocom Edge voice-engine prototype.

## Existing voice components

The current voice pipeline is documented in
[VOICE_E2E_SETUP.md](../docs/VOICE_E2E_SETUP.md). Its components are installed
on the Android device; their implementations and model files are not present in
this repository:

| Role | Existing component | Runtime |
| --- | --- | --- |
| Speech recognition | Parakeet TDT via sherpa-onnx | ONNX Runtime |
| Voice activity detection | Silero VAD | ONNX Runtime |
| Speech synthesis | Supertonic v3 | MNN |

[BENCHMARK_AUDIO8_ASR.md](../docs/BENCHMARK_AUDIO8_ASR.md) also documents a
separately benchmarked ONNX speech-recognition model; it is not the ASR used
by the documented voice pipeline.

The device paths and existing app's launch procedure are recorded in the voice
setup document. The staged work is in [PLAN.md](PLAN.md).

## Parakeet 110M file test

`vocom-asr` uses the sherpa-onnx 1.13.6 native library to transcribe a mono WAV
with the existing Parakeet TDT INT8 model. Set `SHERPA_ONNX_LIB_DIR` to the
directory containing compatible sherpa-onnx and ONNX Runtime shared libraries;
they also need to be visible to the dynamic loader at runtime.

```sh
SHERPA_ONNX_LIB_DIR=/path/to/lib LD_LIBRARY_PATH=/path/to/lib \
  cargo run --release --features asr --bin vocom-asr -- \
  /path/to/parakeet-model /path/to/audio.wav
```

The model directory must contain `encoder.int8.onnx`, `decoder.int8.onnx`,
`joiner.int8.onnx`, and `tokens.txt`. This is an offline WAV diagnostic, not
yet a streaming integration. Use platform-matched libraries and a suitable
cross-compiler for Android.

## llama.cpp text test

Start a local llama.cpp server with the Ling 3.0 Tiny model, then run:

```sh
VOCOM_LLM_URL=http://127.0.0.1:8080 cargo run --release --bin fusion-llm -- 'Hello!'
```

The URL defaults to `http://127.0.0.1:8080`. This sends one non-streaming
request with thinking disabled and is used by the manual turn runner.

## Conversational voice test

The Rust program serves a local browser client:

```sh
cd vocom_edge
cargo run --release
```

Open `http://127.0.0.1:18765/` on the same machine and select **Start conversation**. Speak, pause for about a second, and wait for the response to finish before speaking again. The server accepts requests only from that local page origin and requires configured engine paths. To connect from Android to a development host, use `adb reverse tcp:18765 tcp:18765`.

This prototype uses a simple microphone level threshold rather than Silero VAD; noise or quiet speech may cause missed or false turns. It does not support barge-in, streaming, unattended startup, or reliable screen-off capture. Models reload on each turn. Browser track settings alone do not prove echo cancellation quality. On Android, the launch script stores recent chat history in `VOCOM_HISTORY_FILE` (by default `$VOCOM_HOME/history.json`); delete that file while the server is idle to start a new conversation. This history contains conversation text in plaintext.

## Android test configuration

The current device deployment uses `/data/local/tmp/vocom-edge` for the Rust
binaries and matching sherpa-onnx 1.13.6 libraries. The Supertonic 3 MNN CLI
is built from [native/supertonic_main.cpp](native/supertonic_main.cpp) with
[native/build-supertonic-android.sh](native/build-supertonic-android.sh), an
MNN checkout, Android NDK, and platform MNN libraries. The build applies an
English language tag required by Supertonic 3; the current wrapper is English-only.
It expects a model
directory containing `config.json` and an `mnn_models` directory holding the
Supertonic files. On this device, `/data/local/tmp/vocom-edge-tts` uses links
to the existing `/data/local/tmp/models/supertonic_v3` files.

Run `scripts/run-android.sh` on the device in the foreground after starting
llama-server with Ling on `127.0.0.1:18081`. The script assumes the device's
existing `/data/local/tmp/lib` MNN libraries and the paths above; override
`VOCOM_HOME`, `VOCOM_ASR_MODEL`, `VOCOM_TTS_MODEL`, or `VOCOM_LLM_URL` if needed.
It does not install a boot service or start llama-server. Open the page on the
device at `http://127.0.0.1:18765/`.

## Shared language-model engine

llama.cpp remains independent of Vocom Edge so other projects can use it. The
existing Android/ADB controller is in [fusion_ai_core/engine.py](../fusion_ai_core/engine.py),
and the staged Android binaries and libraries are in
[builds/android-aarch64](../builds/android-aarch64/). These existing artifacts
are Android-specific; supporting another platform requires its own build and
integration.
