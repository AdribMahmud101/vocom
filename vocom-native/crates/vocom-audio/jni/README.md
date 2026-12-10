# Android JNI audio bridge

`vocom_audio_jni.c` implements the measured HeadlessVoice audio contract
(PROVEN_CONTRACT.md §Audio I/O) directly through JNI calls into
`android.media.AudioRecord` / `AudioTrack`. `src/android.rs` is the Rust
wrapper; it links the shared library produced here via
`#[link(name = "vocom_audio_jni")]`.

## Build (NDK 27.2.12479018, no host cross-compile performed in this round)

```sh
NDK=$HOME/Android/Sdk/ndk/27.2.12479018
cmake -S crates/vocom-audio/jni -B /tmp/vocom-audio-jni-build \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/vocom-audio-jni-build
# push libvocom_audio_jni.so alongside the Rust cdylib into /data/local/tmp/vocom-edge/
```

## Contract mapping

| Contract fact | Implementation |
|---|---|
| `AudioRecord` 44100 Hz mono s16; minBuf 3584, use 7056 | `vocom_audio_init` computes `max(7056, 2*getMinBufferSize())` |
| 20 ms frame = 882 samples | `frame_samples = rate * frame_ms / 1000`; read loops until full |
| Capture never stops during playback | only `startRecording()` is called in `start`; `stop()` is explicit |
| `AudioTrack` MODE_STREAM | `AudioTrack(STREAM_MUSIC, rate, CHANNEL_OUT_MONO, PCM_16BIT, min, MODE_STREAM)` |
| `write()` only queues; completion = `dur_ms + 250` | `vocom_audio_write` calls `AudioTrack.write` and returns; `played_ms()` tracks accepted samples; hosts must wait `JniAudioHost::completion_wait` before reporting completion |
| Barge-in `pause()` + `flush()` | `vocom_audio_flush` does both in one bridge call; `write()` resumes via `play()` |
| STREAM_MUSIC max at init | `AudioManager.getStreamMaxVolume(STREAM_MUSIC)` → `setStreamVolume(max)` |
| Platform AEC (guarded) | `platform_aec` flag → `AcousticEchoCanceler.create(session)` + `NoiseSuppressor.create(session)`, each behind `isAvailable()` |

Every entry point attaches the calling thread to the JVM (the Rust pipeline
actor is not the Java thread that created the host). Global refs are used for
all Java objects and released in `vocom_audio_destroy`. The JNI class/method
cache (`g_cache`) is process-wide and initialized once by the first host; only
one `JniAudioHost` should be constructed at a time.

Known contract seam: the frozen `AudioHost` trait has no playback-clock method,
so `JniAudioHost::played_ms()` (and `CpalAudioHost::played_ms()`) are inherent
methods the pipeline/host must call for the truncation math; `write_frames()`
queues only, and callers must wait `completion_wait(samples)` before reporting
a reply complete.
