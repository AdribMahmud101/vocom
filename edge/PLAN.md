# Voice engine implementation plan

1. Prove the browser audio host can capture and play on the target, including
   screen-off operation. A manual recording page is implemented, but has not
   been verified on the target. Record AEC settings and memory, and test
   interruption using real speech and the actual microphone/speaker route.
2. Provide a local Rust service for the browser and supervise its connection.
   Keep the service loopback-only while the transport is developed.
3. Integrate Silero VAD and Parakeet 110M through supported native interfaces,
   connect the existing llama.cpp server running Ling 3.0 Tiny, and integrate
   Supertonic 3 using MNN. Confirm the models and libraries are deployable
   outside the existing Android app. A non-streaming WAV-to-WAV turn using all
   three engines has been tested on Android; the browser microphone path and
   Silero VAD are pending verification and integration respectively.
4. Implement cancellation across playback, TTS and LLM, and reject stale audio
   after an interruption. Measure end-to-end latency and false interruptions.
5. Package a browser host and launcher for each target. Validate permissions,
   restart, reboot, device reconnection, thermals and a 24–48 hour soak.

The first slice is an audio diagnostic, not a working voice assistant: the
screen-off browser problem and existing app-only engine integration must be
resolved before the complete pipeline can be verified.
