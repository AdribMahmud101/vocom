# P1 platform-AEC probe result (verbatim)

Date: 2026-11-30
Device: OnePlus 11, `eb3cea7b` (USB dropped mid-probe; switched to wireless `192.168.0.104:5555`)
Runtime: headless `app_process` as root via `su`, no display touched
Probe source: `/tmp/opencode/HeadlessVoiceAec.kt` (Kotlin 2.4.21, `object HeadlessVoiceAec`, stable class name)
Dex: `/tmp/opencode/aecbuild/classes.dex` → `/data/local/tmp/vocom-edge/aecprobe.dex`
Raw log: `/tmp/opencode/P1_AEC_PROBE_RAW.txt`
STREAM_MUSIC volume: set to 160 (range 0..160) immediately before the run
Playback source: `/data/local/tmp/vocom-edge-tts/test.wav` (44100 Hz mono PCM16, 208896 bytes = 2368 ms), looped 3x to cover each 8 s capture
RMS: mean/max of 20 ms (882-sample) frame RMS, normalized by 32768, computed on-device in Kotlin

## isAvailable (printed by probe)

```
AVAILABILITY AcousticEchoCanceler.isAvailable()=true
AVAILABILITY NoiseSuppressor.isAvailable()=true
```

## Final run — phase results (verbatim)

| Phase | Input source | Effects | avgRms | peakRms | overallRms |
|---|---|---|---|---|---|
| BASELINE (3 s ambient, no playback) | MIC (1) | none | 0.037000 | 0.086184 | 0.040926 |
| NO_AEC (8 s playback loopback) | MIC (1) | none | 0.152541 | 0.468157 | 0.205956 |
| AEC_ON (8 s playback loopback) | MIC (1) | AEC+NS created, setEnabled=0, enabled=true, hasControl=true | 0.150989 | 0.484275 | 0.205914 |
| DIAG_VC_AEC (diagnostic, 8 s loopback) | VOICE_COMMUNICATION (7) | AEC+NS created, setEnabled=0, enabled=true, hasControl=true | 0.009972 | 0.448106 | 0.042075 |

## Gate verdict

Gate: AEC-on loopback `avgRms <= 0.02` (with no-AEC expected near ~0.1439 baseline 0.1439 from PROVEN_CONTRACT.md).

```
GATE_INPUT aecAvailable=true nsAvailable=true effectsCreated=true
GATE_INPUT noAecAvgRms=0.152541 aecOnAvgRms=0.150989 gateMax=0.020000
GATE_RESULT FAIL
```

**Verdict: FAIL for the architecture as specified (MIC source).** No-AEC avg 0.152541 matches the documented ~0.1439 loud-echo baseline; AEC_ON avg 0.150989 is essentially unchanged (0.0016 lower). Platform AEC/NS report available, created, enabled and under control, but do not collapse speaker echo on the `AudioSource.MIC` capture path.

**Critical diagnostic:** with `AudioSource.VOICE_COMMUNICATION` (source=7), the *same* playback loopback with the *same* enabled AEC+NS produces `avgRms=0.009972` — under the 0.02 gate. This strongly suggests the device's AEC only receives a usable far-end echo reference on the VOICE_COMMUNICATION capture path, not on MIC. Switching the full-duplex capture source (and likely routing far-end playback as USAGE_VOICE_COMMUNICATION) is the candidate architecture change.

## Verbatim final-run stdout

```
=== P1 PLATFORM-AEC PROBE: com.vocom.HeadlessVoiceAec (Kotlin) ===
device=OnePlus11/eb3cea7b mode=headless runtime=app_process(root)
AVAILABILITY AcousticEchoCanceler.isAvailable()=true
AVAILABILITY NoiseSuppressor.isAvailable()=true
WAV path=/data/local/tmp/vocom-edge-tts/test.wav pcmBytes=208896 durationMs=2368
--- PHASE BASELINE (3000 ms ambient, NO playback, NO effects) ---
EFFECTS attach=false sessionId=217 source=1 (no AudioEffect on this session)
CAPTURE elapsedMs=3028 bytes=262836
STATS BASELINE frames=149 samples=131418 avgRms=0.037000 peakRms=0.086184 overallRms=0.040926
--- PHASE NO_AEC (8000 ms playback loopback, NO effects) ---
EFFECTS attach=false sessionId=225 source=1 (no AudioEffect on this session)
PLAYBACK trackBufBytes=208896 minBufBytes=7072 streamMusicVolume=max(160, set via cmd)
PLAYER loops=3 fileDurMs=2368 pcmBytes=208896
CAPTURE elapsedMs=8003 bytes=700308
STATS NO_AEC frames=397 samples=350154 avgRms=0.152541 peakRms=0.468157 overallRms=0.205956
--- PHASE AEC_ON (8000 ms playback loopback, AEC+NS attached) ---
EFFECTS attach=true sessionId=241 source=1 aecCreated=true aecSetEnabled=0 aecEnabled=true aecHasControl=true nsCreated=true nsSetEnabled=0 nsEnabled=true nsHasControl=true
PLAYBACK trackBufBytes=208896 minBufBytes=7072 streamMusicVolume=max(160, set via cmd)
PLAYER loops=3 fileDurMs=2368 pcmBytes=208896
CAPTURE elapsedMs=8016 bytes=700308
STATS AEC_ON frames=397 samples=350154 avgRms=0.150989 peakRms=0.484275 overallRms=0.205914
--- PHASE DIAG_VC_AEC (diagnostic: VOICE_COMMUNICATION source, AEC+NS enabled) ---
EFFECTS attach=true sessionId=257 source=7 aecCreated=true aecSetEnabled=0 aecEnabled=true aecHasControl=true nsCreated=true nsSetEnabled=0 nsEnabled=true nsHasControl=true
PLAYBACK trackBufBytes=208896 minBufBytes=7072 streamMusicVolume=max(160, set via cmd)
PLAYER loops=3 fileDurMs=2368 pcmBytes=208896
CAPTURE elapsedMs=8003 bytes=696780
STATS DIAG_VC_AEC frames=395 samples=348390 avgRms=0.009972 peakRms=0.448106 overallRms=0.042075
--- GATE ---
GATE_INPUT aecAvailable=true nsAvailable=true effectsCreated=true
GATE_INPUT noAecAvgRms=0.152541 aecOnAvgRms=0.150989 gateMax=0.020000
GATE_RESULT FAIL
=== END PROBE ===
```

## Earlier runs (verbatim key numbers)

Run 1 — effects created but **disabled** by `create()` (probe bug, invalid for gate):
```
AVAILABILITY AcousticEchoCanceler.isAvailable()=true
AVAILABILITY NoiseSuppressor.isAvailable()=true
STATS BASELINE frames=147 samples=129654 avgRms=0.041378 peakRms=0.145469 overallRms=0.050924
STATS NO_AEC frames=397 samples=350154 avgRms=0.148435 peakRms=0.471862 overallRms=0.202940
EFFECTS attach=true sessionId=161 aecCreated=true aecEnabled=false nsCreated=true nsEnabled=false
STATS AEC_ON frames=396 samples=349272 avgRms=0.150469 peakRms=0.466036 overallRms=0.207272
GATE_RESULT FAIL
```

Run 2 — explicit `setEnabled(true)` added (valid MIC-source gate attempt):
```
STATS BASELINE frames=147 samples=129654 avgRms=0.016591 peakRms=0.026457 overallRms=0.017370
STATS NO_AEC frames=397 samples=350154 avgRms=0.151149 peakRms=0.469575 overallRms=0.206731
EFFECTS attach=true sessionId=201 aecCreated=true aecSetEnabled=0 aecEnabled=true aecHasControl=true nsCreated=true nsSetEnabled=0 nsEnabled=true nsHasControl=true
STATS AEC_ON frames=397 samples=350154 avgRms=0.151804 peakRms=0.475815 overallRms=0.208399
GATE_RESULT FAIL
```

## Device quirks / build notes

1. USB serial `eb3cea7b` stopped resolving mid-probe (`device not found`); all later commands used `adb -s 192.168.0.104:5555` per the standing instruction. Nothing was disconnected/reset.
2. `kotlinc` needs `-classpath $HOME/Android/Sdk/platforms/android-36/android.jar` (host JDK has no Android platform classes); otherwise unresolved `android.media.*` references.
3. `d8` 36.0.0 emits many warnings: Kotlin metadata version 2.4.0 > supported 2.2.0 (`Should never be called` during metadata rewrite). Non-fatal: exit 0, dex runs correctly.
4. `AcousticEchoCanceler.create()` / `NoiseSuppressor.create()` returned effects with `enabled=false` on first run; explicit `setEnabled(true)` returns `0` (SUCCESS) and yields `enabled=true`, `hasControl=true`. Probe must enable explicitly.
5. `app_process` does not exit when Kotlin `main` returns (audio threads linger), so adb shell hangs; fixed with `kotlin.system.exitProcess(0)` at end of `main`.
6. Ambient baseline varied across runs (0.016591, 0.037000, 0.041378) — device noise floor is not stable; no-AEC/AEC_ON loopback numbers were stable (~0.15).
7. `DIAG_VC_AEC` peakRms stayed high (0.448106) despite avg 0.009972 — likely a short start-of-capture transient; avg is the gate metric.
