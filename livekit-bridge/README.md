# Vocom remote voice test

The native Android test app publishes its processed microphone and plays the Vocom reply track. The Rust bridge runs on the headless server and sends complete utterances to the loopback `vocom-edge` API. The bridge reads mic frames during HTTP work and playback. A new speech onset discards the current reply and clears the queued WebRTC source audio. The upstream `/turn` binary may still finish work after the bridge drops the HTTP request.

## Start a test session

1. Use a trusted LiveKit deployment and private room for one client and one Vocom bridge. Issue separate, short-lived room-scoped tokens with publish and subscribe grants. The bridge token represents Vocom. Set `VOCOM_CLIENT_ID` to the identity in the client token. Keep API signing keys on the server.
2. Run the existing edge supervisor and check `http://127.0.0.1:18080/health` with Android’s `/system/bin/curl`. For a remote-only trial, use the supervisor's `vocom-edge/voice.stop` sentinel to keep the local loop idle. The bridge needs the edge HTTP port only.
3. In the ARM64 chroot, build the bridge with `cargo build --release --locked`. Use Clang for the SDK's native WebRTC dependencies. Run `target/release/vocom-livekit-bridge` with `LIVEKIT_URL`, `LIVEKIT_TOKEN`, and `VOCOM_CLIENT_ID` in its environment.
4. Build the separate Android app with JDK 17 and `./gradlew assembleDebug` from `../livekit-client`. Install `build/outputs/apk/debug/VocomClient-debug.apk` on the microphone device. Open Vocom, enter the LiveKit `wss://` URL and client token, then connect and grant microphone access.
5. Speak and listen for the reply. Speak over a longer reply and confirm the old reply stops and the new utterance gets a response. Repeat with no one speaking during playback to check for self-triggering, then repeat at different speaker volumes and on the intended headset route.

The test path uses energy-based endpointing over the incoming microphone track. It buffers one turn and one reply at the existing edge API boundary, so it can test continuous capture and interruption while faster engine streaming and server-side cancellation remain separate work. Client-side AEC stays in the native audio stack.

## References

- [LiveKit raw media tracks and Rust audio APIs](https://docs.livekit.io/transport/media/raw-tracks/)
- [LiveKit Android quickstart](https://docs.livekit.io/transport/sdk-platforms/android/)
- [LiveKit signaling, ICE and TURN ports](https://docs.livekit.io/transport/self-hosting/ports-firewall/)
