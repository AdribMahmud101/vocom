# STREAM_L1_REPORT.md — L1 streaming end-pointing (stream-asr-daemon + Kotlin policy)

VERDICT (see §7 for the one-line form): YES — a streamed utterance can end
text-aware via the punctuation gate (and the daemon endpoint fires on utterance
end but not on mid-utterance gaps); a 600–900 ms hesitation pause does NOT
fire. LoopAndroid's integrated path is compile/unit-test verified only —
real-voice gate is the supervisor's after dex deploy (see §6).

Date: 2026-11-30. Two components: (A) resident Rust streaming recognizer at
/home/adrib/vocom/stream-asr/; (B) Kotlin loop integration in
/home/adrib/vocom/vocom-native/android-runner/ (LoopRunner.kt +
LoopAndroid.kt). The /turn WAV blob protocol is unchanged; L1 changes ONLY
the turn-end decision and adds live partials. Live voice stack was never
killed, restarted, or hot-swapped during this work (§5).

## 1. Architecture (unchanged edges, new decision core)

Kotlin loop captures 44.1 kHz mono PCM16 frames (882 samples / 20 ms) →
amplitude VAD + new `StreamingEndpointPolicy` → on fire, unchanged WAV POST
to vocom-edge :18080/turn → offline warm-asr-daemon → LLM (F6) → warm TTS.

- Daemon socket: `/data/local/tmp/stream-asr/stream.sock` (separate from
  warm-daemons' sockets). Resident process: `stream-asr-daemon` (pid 14446
  at report time), model resident in ~3.1 s at boot.
- Model: streaming GigaAM v4 re-export, 320 ms chunk mode, at
  `/data/local/tmp/models/stream-gigaam-320` (`encoder.int8.onnx`,
  `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`). Unmodified
  sherpa-onnx 1.13.6 device .so, OnlineRecognizer (neMo transducer, greedy).
- The loop feeds each captured 20 ms frame batch to the daemon while speech
  is active (16 frames = 320 ms per AUDIO command, matching the model's
  chunk mode). The daemon resamples 44.1 kHz → 16 kHz in-stack (sherpa
  feature extractor — the same path the warm daemon uses), so the loop's
  44.1 kHz capture contract and VAD constants are untouched.
- The Kotlin policy (`StreamingEndpointPolicy`, pure, host-unit-testable):
  fire the turn when silence counter ≥ 500 ms AND (partial ends with
  `[.?!]` OR daemon IsEndpoint fired); HARD fallback at 1200 ms of silence
  regardless of partial; 15 s cap and 170 ms min-speech guard kept; speech
  resume resets the silence counter and continues the same utterance.
  On connection loss or daemon absence it falls back to the historical
  pure-VAD rule (500 ms blind) — the loop can never brick.
- Observability: every decision logs
  `STREAM decision=<label> rms=<..> silence_ms=<..> partial_tail="<last 48>" endpoint=<bool> stream_available=<bool>`
  plus `final="<first 120>"` on fires (from the daemon's FINISH/InputFinished
  result), and `STREAM start available=<bool>` per speech start, and a
  `STREAM decision=HOLD` line only on the first hold of each silence episode
  (no per-frame flood). No barge-in, playback, pre-roll, side-buffer,
  AEC/NS, or gain code was touched.

## 2. Daemon protocol (line-based, persistent connection)

Commands (one ASCII line each); responses are single lines. `partial`/`final`
are "everything after the key", sanitized to one line on the daemon side
(\n \t \r \0 → space).

```
RESET\n                                    -> R
AUDIO <n>\n + <n raw PCM16LE 44.1 kHz>     -> P ep=<0|1> dms=<float> partial=<text>
FINISH\n                                   -> F dms=<float> ep=<0|1> final=<text>
PING\n                                     -> OK
(anything else)                            -> ERR <msg>
```

- `dms` = daemon-side processing ms for that command (accept + decode drain;
  for FINISH: InputFinished + drain = finalize ms).
- `ep` = sherpa `IsEndpoint()` evaluated after that chunk's decode drain.
- `RESET` creates a fresh `OnlineStream` (new utterance). `AUDIO` feeds the
  current stream. `FINISH` maps to `InputFinished` + drain.
- Server: thread-per-connection; a `Mutex<()>` guards recognizer calls only
  during command processing, never while awaiting client input, so an idle
  connection can never wedge the daemon for the next one. Socket chmod 0777
  after bind (same pattern as warm daemons). Daemon logs each command via
  stderr (`[stream] conn# AUDIO bytes=.. dms=.. ep=.. plen=..`), redirected
  to `stream-asr-daemon.log` by device-start.sh.

### Endpoint rules (empirically probed on-device, not assumed)

sherpa 1.13.6 exposes rule1/rule2 MinTrailingSilence + rule3
MinUtteranceLength. Probes (bench client + daemon stderr) showed rule1 is a
PURE trailing-silence rule (fires on ambient with no speech at all), rule2 is
SPEECH-REQUIRED, rule3 is the length safety cap. L1 config (passed explicitly
by device-start.sh, also the binary defaults):

| Rule | Value | Meaning |
|---|---|---|
| rule1 | 999 s (disabled) | pure-trailing rule off → ambient/energy alone never endpoints |
| rule2 | 2.0 s | speech + 2 s trailing silence → endpoint |
| rule3 | 20 s | utterance-length safety (Kotlin caps at 15 s first) |

Why 2.0 s: it must sit above mid-utterance hners like turn.wav's 1.3 s gap
(2.90–4.20 s) and 1.25 s gap (9.60–10.85 s). With 1.2 s thresholds the
daemon wrongly endpointed at audio_ms=4800 inside the 1.3 s gap; with 2.0 s
neither gap fires (§3).

## 3. On-device file-based bench (Gate 1)

Bench client `stream-bench` feeds a WAV over the socket in 320 ms chunks
(realtime pace), printing per-chunk `dms/ep/partial tail`, endpoint events,
and finalize ms. Runs as root via `su -c` (SELinux exchange like the warm
shims). Daemon: stream-asr-daemon pid 14446, rules 999/2.0/20, model
resident ~3.1 s. No live process was disturbed.

| Run | File | Chunks | dms_avg | dms_max | Endpoint events | Finalize | Exit |
|---|---|---|---|---|---|---|---|
| 1 | turn.wav (16.23 s, ends "...transformed", no period) | 51 | 53.6 ms | 85.8 ms | **0** (1.3 s + 1.25 s mid-file gaps: no endpoint) | 0.1 ms | 0 |
| 2 | turn.wav + 3000 ms appended silence | 61 | 54.6 ms | 95.2 ms | **1** at audio_ms=18560 = 2329 ms into trailing silence | 0.1 ms | 0 |
| 3 | probe-ambient.wav (2.94 s) + 3000 ms trailing | 19 | 52.6 ms | 90.1 ms | **0** (no speech → never endpoints) | 0.0 ms | 0 |

Partial arrival: first non-empty partial at chunk 4 (~1280 ms audio); per-chunk
round-trip (decode + socket) ~55 ms average against the 320 ms cadence.
Logs: `/data/local/tmp/stream-asr/bench-final-{turn,utterance,ambient}.log`.

HONEST CAVEATS (they determine the verdict wording):
- The daemon endpoint observes reality at ~2.33 s after silence onset
  (2.0 s nominal + ~330 ms chunk-detection lag), i.e. AFTER the Kotlin
  1200 ms hard fallback. The endpoint flag is therefore belt-and-braces for
  long silences, not the early signal.
- The operative text-aware early path is the PUNCT gate: complete sentences
  whose 500 ms-silence partial ends with [.?!] end the turn at ~500 ms.
  turn.wav ends WITHOUT sentence punctuation ("...familiar face
  transformed"), so its real-voice ending would rely on the FIRE_HARD
  1200 ms fallback (700 ms slower than the legacy blind-500).
- `final` after FINISH on the trailing-silence run ends "...in that" —
  benign model suffix on appended zeros; partials during real speech are
  unaffected.

## 4. Host JVM unit tests (Gate 2)

`kotlinc LoopRunner.kt LoopRunnerTest.kt -include-runtime -d
/tmp/vocom-l1-test.jar && java -cp /tmp/vocom-l1-test.jar
com.vocom.LoopRunnerTest` — note: the jar has no main manifest (LoopRunnerTest
is an `object` with @JvmStatic main), so run via `java -cp … com.vocom.LoopRunnerTest`.

Output:

```
PASS: LoopRunner VAD/barge-in/truncation tests
TEST_EXIT=0
```

Coverage (all in LoopRunnerTest.kt, all passing):
- (L1-a) silence 500 ms + sentence punctuation → FIRE_PUNCT.
- (L1-b) silence 500 ms + daemon endpoint → FIRE_ENDPOINT.
- (L1-c) 900 ms hesitation without punct/endpoint → CONTINUE (no fire).
- (L1-c2) 500 ms silence without punct/endpoint → CONTINUE (beats blind VAD).
- (L1-d) 1200 ms silence → FIRE_HARD regardless of partial.
- (L1-e) speech resume resets silentMs; same utterance then ends text-aware.
- (L1-f) daemon absent → FIRE_FALLBACK at 500 ms (pure-VAD legacy path).
- (L1-g) speech ≥ 15 s → FIRE_MAX.
- (L1-h) silence before 170 ms of speech → CONTINUE (min-speech guard).
- (L1-i) endsWithSentencePunct (.?! / trailing space / empty / no-punct).
Plus all pre-existing VAD/barge-in/truncation/pre-roll/side-buffer tests.

One bug was found and fixed during verification: the L1-g helper loop extracted
the LAST decision (CONTINUE after the post-fire reset); it now latches the
first non-CONTINUE. Policy code itself was correct as written.

## 5. Build + dex proof (Gate 3)

```
cd /home/adrib/vocom/vocom-native/android-runner && bash build.sh
# -> Built /tmp/vocom-android-runner-build/classes.dex    BUILD_EXIT=0
sha256 classes.dex = 08938315da6d693322b8bc2409b5939129ebf19d2b5e97d73c58138ba0f85fd2
```

d8 (R8 8.10.9-dev) prints an internal `Hv0: Should never be called` stack
trace (kotlin-metadata/r8dev mismatch noise) but emits a complete dex; exit 0
and contents below prove it is not a partial artifact. `strings` on the new
dex:

```
Lcom/vocom/LoopRunner;
Lcom/vocom/LoopAndroid;
Lcom/vocom/ProbeDump;
com/vocom/StreamAsrClient
Lcom/vocom/StreamAsrClient;
%Lcom/vocom/StreamAsrClient$Companion;
"Lcom/vocom/StreamAsrClient$Update;
Lcom/vocom/StreamDecision;
#Lcom/vocom/StreamingEndpointPolicy;
-Lcom/vocom/StreamingEndpointPolicy$Companion;
logStreamDecision
logStreamDecision$default
```

LoopRunnerTest count in dex: 0 (excluded by build.sh by design). Size: new
dex 2.5 MB vs deployed `/data/local/tmp/vocom-edge/android-runner.dex` 2631204
bytes — the deployed dex was NOT touched (supervisor owns the swap).

Daemon binaries (host `/home/adrib/vocom/stream-asr/dist/`):
`stream-asr-daemon` sha256 b719798eb222ef04abad90f4f3035dccb48ba9c0c1ff10040449729f9a9bc7f5 (562.1K, aarch64),
`stream-bench` sha256 753f136188af0a2ce0ffe88143b3d48904091cd7c4ed2980d8f14f8e1ddb6192 (471.1K).

## 6. Deploy / rollback (supervisor)

Prerequisite state (already true): binaries pushed at
`/data/local/tmp/stream-asr/bin/`, daemon running as pid 14446 with correct
rules. Daemon deploy/refresh (idempotent; does NOT touch any other service):

```
adb -s 192.168.0.104:5555 shell "su -c 'sh /data/local/tmp/stream-asr/device-start.sh'"
```

Dex deploy + real-voice gate: the supervisor's established path (their
revert2.sh pattern) from build output `/tmp/vocom-android-runner-build/classes.dex`
→ `/data/local/tmp/vocom-edge/android-runner.dex`, then the existing loop
launcher/restart. This agent never deployed the dex.

Rollback (daemon only; kills ONLY the pidfile-recorded, cmdline-verified
stream-asr-daemon):

```
adb -s 192.168.0.104:5555 shell "su -c 'sh /data/local/tmp/stream-asr/device-stop.sh'"
```

Rollback (full L1): daemon stop command above + supervisor redeploys the
previous dex via revert2.sh. With no dex change the loop is byte-identical to
the fixed F1–F6 build; with no daemon the new dex falls back to pure VAD
(500 ms blind) indefinitely — L1 can never brick the loop.

Known limits / not yet proven:
- LoopAndroid integrated path (pre-check ordering, HOLD-restore of
  vad.speaking/silentMs, STREAM log lines) is compile + unit-test verified
  only; no live run yet (no dex deploy). Run a real voice session and check
  `STREAM decision=` lines in kotlin-loop.log.
- Barge-in-seeded captures (THINKING/PAUSED_SPEAKING CUT paths) bypass
  streamStart → policy.speaking false → pure VAD for those turns only
  (barge-in machinery untouched per spec).
- Partials can be ~320 ms stale at decision time (batch cadence).
- Unpunctuated utterance endings hit the 1200 ms hard fallback, not an early
  text-aware fire (§3 caveats).

## 7. Verdict

VERDICT: YES — a streamed utterance ends text-aware (punct gate at ~500 ms for
complete sentences; daemon endpoint proven to fire on utterance end and NOT on
1.3 s/1.25 s mid-file gaps or ambient) while a mid-utterance 600–900 ms
hesitation pause does NOT fire; caveat: unpunctuated endings fall to the
1200 ms hard fallback (daemon endpoint ~2.33 s arrives later) and LoopAndroid
is compile/unit-test verified only pending supervisor deploy.
