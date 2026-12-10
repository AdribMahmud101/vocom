# Voice Loop Barge-In & Time-To-First-Speech Analysis

**Date:** 2026-11-30
**Scope:** Kotlin headless loop (`android-runner/LoopAndroid.kt` + `LoopRunner.kt`) vs. turn pipeline (`fusion_env/fusion_ai_core/vocom_edge`), deployed on OnePlus 11 (eb3cea7b / wireless 192.168.0.104:5555).
**Symptoms reported (user, verbatim):** "the time to first speech it misses maybe self barging issue that skips answer and let me at wait" / "time to first speech is hig latency and the response maybe missing because of salf barging in".

---

## 1. Executive summary

Both symptoms are confirmed and root-caused. They are **not** caused by echo/AEC (the AEC probe proves self-echo residual peaks at 0.0816 RMS, far below the 0.12 playback gate — see §2). They are caused by **four implementation bugs in the Kotlin loop** plus **two structural properties of the turn pipeline**:

- The loop stays locked in `SPEAKING` state for **double the reply duration** (dead air), so speech during that window is misclassified as barge-in and **silently discarded** — no turn is ever sent ("skips answer and let me at wait").
- A hair-trigger 1-frame, idle-threshold gate during `THINKING` **cancels in-flight turns** on any room noise, throwing away a completed LLM+TTS answer without playing it.
- Genuine barge-in discards the words spoken during confirmation, and there is **no pre-roll buffer**, so the first ~60 ms of every utterance is clipped (contributing to `ASR returned no text` → HTTP 500).
- Time-to-first-speech remains ~3.5–4.5 s after end-of-speech because the pipeline is fully serialized and `vocom-llm.real` requests `stream:false, max_tokens:128` — the LLM generates **all 128 tokens** before the wrapper truncates to 25 words, and the TTS synthesizes the entire reply before the first sample is audible.

---

## 2. Evidence: AEC is exonerated (probe data)

Instrumented probe (`probes/ProbeDump.kt`, VOICE_COMMUNICATION source, platform AEC+NS, max speaker volume, 20 ms frames @ 44.1 kHz):

| Condition | avg RMS | peak RMS | frames ≥0.045 | frames ≥0.08 | frames ≥0.12 |
|---|---|---|---|---|---|
| Ambient, no playback | 0.0068 | 0.027 | 0 | 0 | 0 |
| Self-playback loopback (test.wav ×N, 10 s) | 0.0019 | **0.0816** | 3 (longest run 3) | 1 | **0** |

**Conclusion:** the playback barge-in gate (`max(0.12, noise×8)`, 4-frame confirm) can never fire on self-echo. The earlier "turn churn" was misdiagnosed; its true causes are Bugs 1–3 below. Idle threshold 0.045 + 3-frame confirm is safe in ambient noise (peak 0.027).

---

## 3. Live log evidence (instrumented run, 2026-11-30)

Filter of `/data/local/tmp/vocom-edge/kotlin-loop.log` (all `PLAYBACK_GATE_CONFIRM` flood removed):

```
LoopAndroid starting (full-duplex voice loop)
AEC created=true enabled=true
NS created=true enabled=true
LoopAndroid audio ready gain=1.25
SPEECH_START idle rms=0.1343 noise=0.008107 threshold=0.045000 confirm=3
TURN responseCode=200
SPEECH_START playback rms=0.1948 noise=0.008107 threshold=0.120000 confirm=4
playback PAUSED playedMs=7000
playback RESUMED from 7000
playback COMPLETE -> quiet-gate
quiet-gate re-armed
SPEECH_START idle rms=0.1279 noise=0.004155 threshold=0.045000 confirm=3
TURN responseCode=200
SPEECH_START playback rms=0.1287 noise=0.004155 threshold=0.120000 confirm=4
playback PAUSED playedMs=9682
playback RESUMED from 9682
playback COMPLETE -> quiet-gate
quiet-gate re-armed
SPEECH_START idle rms=0.1022 noise=0.003946 threshold=0.045000 confirm=3
TURN responseCode=200
playback COMPLETE -> quiet-gate
quiet-gate re-armed
```

Key anomalies:

1. `SPEECH_START playback rms=0.1948` — human-level speech during playback state, yet the reply was only ~2.2–3.0 s of TTS wall; **`playedMs=7000` and `playedMs=9682` are impossible for those replies** unless the loop was still in `SPEAKING` long after audible audio ended. This is the smoking gun for Bug 1: the user spoke into post-reply dead air, was treated as a barge-in on finished audio, `PAUSED`→`RESUMED` a finished track, and the utterance was never captured or answered.
2. No `playback CUT`, no `thinking barge-in CUT` lines appear — but the edge log shows several `ASR returned no text` → HTTP 500 turns and history entries where a spoken follow-up was answered with a stale generic reply, consistent with speech being swallowed by the dead-air window.
3. `playbackHeadPosition` is **cumulative across turns** (`playedMs=7000` then `9682`) — the track is never `stop()/flush()`ed between replies, so head-position-based progress math is wrong (Bug 1b).

Edge log (`/data/local/tmp/vocom-edge.log`) confirms real user utterances the loop DID answer, plus two `ASR returned no text` → 500 failures (Bug 4 pre-roll clip + short-utterance captures).

---

## 4. Bugs in `android-runner/LoopAndroid.kt`

### Bug 1 — `SPEAKING` state lasts **2× reply duration** (dead-air window; primary "skips answer, let me at wait")
`playFrom()` (lines 396–422):
```kotlin
if (slice.isNotEmpty()) {
    audioTrack?.write(slice, 0, slice.size)   // BLOCKS ~sliceDurMs (streams into ~80 ms ring buffer)
}
val start = SystemClock.elapsedRealtime()      // clock starts AFTER write() already consumed the reply
while (!playbackInterrupted && elapsed - start < sliceDurMs + 250) { Thread.sleep(10) }
```
`AudioTrack.write()` in `MODE_STREAM` blocks until the whole slice is consumed (≈ `sliceDurMs`). The completion wait then sleeps **another `sliceDurMs + 250` ms**. Total `SPEAKING` residence ≈ **2× reply + 250 ms**. Example: a 5 s reply → speaker silent at t=5 s, but the loop stays in `SPEAKING` until t≈10.25 s (+0.7 s quiet-gate). All user speech in that window is misrouted to `handleSpeaking` → `PAUSED`→`RESUMED` a finished track → **discarded, no turn sent**. Exactly matches the `playedMs=7000/9682` log lines.

### Bug 1b — cumulative `playbackHeadPosition` corrupts pause/cut progress
The track is never `stop()`/`flush()`ed between replies, so `playbackHeadPosition` accumulates across turns; `replyPlayedMs` computed from it (lines 330–331, 373–376) is nonsense (7 s "played" on a ~4 s reply), breaking truncation ratio and resume offsets.

### Bug 2 — `THINKING` barge-in gate is hair-trigger and **discards the completed answer** ("response missing because of self barging in")
`handleThinking()` (lines 251–271):
```kotlin
val loud = vad.frameIsLoud(samples)          // IDLE threshold 0.045, NO 4-frame confirm
when (bargein.feed(vad.frameMs, loud)) {     // 350 ms continuous → CUT
    BargeinDecision.CUT -> { cancelTurn = true; ... }
}
```
While ASR+LLM+TTS are in flight (2.5–3.5 s), any 350 ms of sound above 0.045 RMS (breath, cough, TV, handling noise) fires `CUT`. Then in `processTurn()`:
```kotlin
val resp = postTurn(wav) ?: return           // if postTurn returns null → stuck in THINKING forever
if (cancelTurn) { state = LoopState.LISTENING; return }   // answer ARRIVED and is DISCARDED
```
The HTTP 200 reply WAV is thrown away unplayed. No new turn is captured either (`handleThinking` never writes to `turnPcm`). Net effect: user waits ~3 s, hears nothing, says it again. Also: if `postTurn()` returns `null` (network error), `state` remains `THINKING` **forever** — loop deadlock.

### Bug 3 — genuine barge-in loses the user's barge-in speech
On a real mid-reply interruption, `BargeinTracker` needs 4 frames (80 ms) to `PAUSE` + 350 ms to confirm `CUT`. None of those frames are appended to `turnPcm`, and `vad.speaking` is never set, so:
- The words spoken during the 430 ms confirmation are dropped.
- After `cutPlayback()` sets `state=LISTENING`, `capturing=false` — a short barge-in phrase ("stop", "no, wait") has already ended and is never captured at all.
- Additionally the single monolithic `audioTrack.write(slice, …)` cannot be interrupted mid-array: `pause()`/`flush()` race the blocking write (write continues filling the buffer on `play()`), which is why the earlier version caused distortion on pause/resume.

### Bug 4 — no pre-roll buffer (clips first ~60 ms of every utterance)
Proven Java loop kept an 80 ms pre-roll ring (`short[] pre = FRAME*5`), prepending the 3 confirmation frames (60 ms) to `turnPcm` at `SPEECH_START`. `LoopAndroid.kt` `handleListening` (lines 170–180) appends only the current frame, chopping the onset of the first word. Contributes to `ASR returned no text` → HTTP 500 for short/quiet utterances (two such 500s observed in edge log).

### Bug 5 (minor) — post-500 state handling
On HTTP 500 the error body is non-RIFF → `audio` empty → `state=LISTENING` (OK), but there is no cooldown/min-duration guard, so short junk captures immediately re-trigger turns (churn amplifier).

---

## 5. Time-to-first-speech: pipeline measurements & causes

Mouth-to-first-audio today ≈ **5.1 s** = 0.5 s silence confirm + ~0.7 s ASR (warm) + LLM + full TTS (warm). Stage-by-stage with sources:

| Stage | Measured | Cause |
|---|---|---|
| Silence confirm | 500 ms | VAD design (already halved in Kotlin core) |
| ASR | ~680–780 ms warm (was 2014 cold) | Warm daemon landed (`warm-daemons/`); ~0.7 s is real Parakeet decode |
| LLM | ~1.0–1.5 s observed; **232 ms** possible on short output | **`vocom-llm.rs` sends `"stream": false, "max_tokens": 128`** (line 38–39). llama-server generates all 128 tokens before responding; the 25-word truncation in the `vocom-llm` sh wrapper happens AFTER full generation (SIGPIPE cannot stop a non-streamed completion). LFM2.5-230M also pads replies with filler second sentences ("What would you like to discuss?..."), inflating TTS length. |
| TTS | 10 words → 1391–1732 ms; 22–25 words → 2036–3035 ms; warm ~2050 ms typical (was 3660 cold) | `vocom-turn.rs` runs ASR→LLM→TTS **fully serialized** and returns ONE WAV after the entire reply is synthesized; `vocom-edge` `run_turn()` waits for the whole runner to exit. Nothing is audible until 100% of the reply is synthesized. |

Net: for a 25-word (~9 s audio) reply, first audio ≈ 0.5+0.7+1.2+2.2 ≈ **4.6 s** after end of speech; then Bug 1 doubles perceived "occupied" time to ~19 s.

Footnote: standalone `vocom-llm` invocation requires `VOCOM_LLM_URL=http://127.0.0.1:18081`; without it the binary defaults to port 8080, fails instantly (the 40 ms empty result in one probe was this, not latency data).

---

## 6. Fix plan (mapped to bugs, with acceptance gates)

| # | Fix | Bug(s) | Gate |
|---|---|---|---|
| F1 | Chunked playback: write in `FRAME_BYTES` chunks inside the playback thread, checking `playbackInterrupted/playbackCut`; completion clock starts **before** the first write; wait only `remaining + 250` once. | 1, 3 | Log: `SPEAKING` residence == reply duration ±250 ms; no dead-air window |
| F2 | Per-reply track reset: on turn start/finish `pause()+flush()` and track head-position **delta** (base offset at `playFrom`), never cumulative head. | 1b | `playedMs` ≤ reply duration in every pause/cut line |
| F3 | `THINKING` gate hardening: use playback-class threshold `max(0.12, noise×8)` + 4-frame confirm for cancel; on CUT, seed `turnPcm` with the triggering frames and enter active capture (don't just return to `LISTENING`); on `postTurn` null/exception always restore `state=LISTENING`. | 2, 3 | Synthetic 0.05 RMS noise burst during THINKING does NOT cancel; deliberate loud speech does and is captured from onset |
| F4 | Capture-during-barge-in: in `PAUSED_SPEAKING`, append frames to a side buffer; on CUT transfer them into `turnPcm` + set `vad.speaking=true` so the barge-in question becomes the next turn immediately. | 3 | Barge-in utterance appears in edge history as `User:` text |
| F5 | Pre-roll ring buffer (80 ms) restored in `handleListening`, prepended at `SPEECH_START`. | 4 | Short utterances no longer produce `ASR returned no text` |
| F6 | LLM: request `"max_tokens": 32` + first-sentence stop (or `stream:true` with early-stop after sentence 1) so generation ends at the words actually spoken. | TTFS | LLM wall ≤ 600 ms for 1-sentence replies |
| F7 | Sentence-chunked TTS in the turn runner: synthesize sentence 1 → return/stream immediately, synthesize remaining sentences while sentence 1 plays. | TTFS | First audio ≤ 1.5 s after end of speech (measured) |

Priority: F1–F5 are correctness (stop losing user speech/answers) and are confined to `LoopAndroid.kt`/`LoopRunner.kt`. F6 is a small patch to `vocom-llm` path (`fusion_env` source or wrapper request override). F7 requires the established Android cross-build (see `warm-daemons/FINDINGS.md`, NDK r27 at `/home/adrib/bench/hexagon/ndk/27.0.12077973`, `cargo ndk -P 28`).

Targets (from SPEC.md / Basic Feature Requirements): sub-800 ms voice-to-voice endgame; <150 ms barge-in mechanical stop (F1's chunked write enables a true ≤100 ms first-chunk pause+flush); context preservation on interruption (F4/F2).

---

## 7. Current deployed state (while fixes are pending)

- Live loop: instrumented Kotlin loop (AEC+NS, gain 1.25), log `/data/local/tmp/vocom-edge/kotlin-loop.log`; stack: llama-server :18081 (LFM2.5-230M Q4_0), vocom-edge :18080, warm ASR/TTS daemons.
- Rollback: Java loop dex (`headlessvoice.dex` + `headless-voice.sh`) still on device; `revert2.sh` pattern proven.
- Boot script `/data/adb/service.d/98-vocom-voice.sh` accepts either loop (`com.vocom.LoopRunne[r]`), guarded setprop, single watchdog.
