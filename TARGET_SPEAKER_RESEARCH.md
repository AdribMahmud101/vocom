# Target Speaker Extraction (TSE) & Multi-Speaker Rejection Research

Date: 2026-12-11
Target runtime: **Vocom** on OnePlus 11 (Snapdragon 8 Gen 2, ARM64 Android 16, Rust + ONNX Runtime `libonnxruntime.so` + Kotlin `AudioRecord` capture loop).
Goal: Ensure the voice assistant **only hears the enrolled owner's voice** and rejects all other speakers — including **short utterances (`"Stop"`, `"Yes"`)** and **overlapping speech** — at real-time conversational latency (<50 ms added).

---

## 1. Evaluation of Candidate Projects

| Project | Paradigm | Speaker-Conditioned? | Streaming / Causal | Latency | Model Size / Footprint | Pretrained ONNX Available? | Verdict for Vocom |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`inworld/voice-isolator`** (`v1-realtime`) | Blind speech enhancement (48 kHz BSRNN) | **No** (foreground only) | Yes (20 ms look-ahead) | ~63 ms | ~58M params | PyTorch/HF | **Reject for identity.** Isolates the *loudest* voice (keeps others if louder, keeps both if equal). Heavy at 48 kHz on mobile CPU. |
| **`vovanphuc/HarmoChrono`** | Blind speech enhancement (48 kHz causal) | **No** (author confirmed no TSE) | Yes (causal) | Low | Compact CPU | Yes | **Denoiser only.** Good for removing noise/reverb/distant babble, cannot lock onto a specific speaker's identity. |
| **`arvazsiddiqui/voxlock`** (**Top Pick**) | **Causal TSE** (REAL-TSE fine-tuned causal BSRNN) | **Yes** (enrollment embedding) | **Yes (causal chunk streaming)** | **~24 ms** | ~27M params (**~79 MB INT8 ONNX**) | **Yes** (`voxlock_chunk_int8.onnx` + enrollment ONNX) | **Best ready-to-deploy TSE.** Built explicitly for voice-agent/STT front-ends; works frame-by-frame so short phrases (`"Stop"`, `"Yes"`) and overlapping speech both work. |
| **`wenet-e2e/wesep`** (Causal `pBSRNN`) | **Causal TSE** (BSRNN + ECAPA-TDNN) | **Yes** (enrollment embedding) | Yes (causal config) | ~32 ms (FFT window) | Configurable | Exportable via `OnnxBSRNN` | **Best custom-training / fine-tuning path** if VoxLock's CPU load needs a smaller custom BSRNN backbone. |
| **`OpenSpeakerBeam-SS`** (`helloooideeeeea`) | **Causal TSE** (Conv-TasNet + S4D SSM) | **Yes** | Yes (causal SSM) | Sub-30 ms | Lightweight | PyTorch (manual ONNX export) | **Strong lightweight fallback** if BSRNN exceeds Snapdragon CPU budget; requires exporting stateful S4D ONNX. |
| **`pDeepFilterNet2` / `TEA-PSE 2.0`** | Personalized Speech Enhancement (PSE) | **Yes** (ECAPA-TDNN) | Yes (causal STFT) | ~20 ms | Very small (~2–5M params) | Research code (no official turnkey ONNX) | Best theoretical mobile efficiency, but lacks turnkey pretrained ONNX checkpoints. |
| **`sherpa-onnx` `CAM++` (`3D-Speaker`)** | **Speaker Verification (SV)** (not extraction) | **Yes** (cosine similarity) | Utterance / sliding window | ~10 ms | **~7–28 MB ONNX** | **Yes** (official `sherpa-onnx` release) | **Best ultra-cheap Layer-1 gate**, but degrades on short phrases (<0.6 s) and cannot separate overlapping talkers. |

---

## 2. Why Short Phrases Break Pure Speaker Verification — and Why Causal TSE Fixes It

- **Speaker Verification (`CAM++` / `ECAPA-TDNN`)** compresses an entire utterance into one embedding vector. Below ~0.6–0.8 s (`"Stop"`, `"Yes"`, `"Wait"`), embedding variance spikes: strict thresholds drop your barge-ins, while loose thresholds let other speakers through.
- **Causal Streaming TSE (`VoxLock` / causal `pBSRNN`)** solves this structurally:
  1. Your voiceprint embedding (`owner.emb`) is computed **once** from a clean 10–15 s enrollment recording.
  2. At runtime, the causal BSRNN processes every **~20–24 ms audio chunk** conditioned on `owner.emb` + carried recurrent hidden state.
  3. Non-owner voices are masked down to near-silence **at the spectral frame level before VAD even triggers**, while your 200 ms `"Stop!"` matches your enrolled pitch harmonics/formants and passes cleanly into VAD + AssemblyAI.

---

## 3. Recommended Architecture for Vocom

```
AudioRecord (44.1 kHz, AEC + NS)
  └─ Downsample 16 kHz (or feed 16 kHz stream)
       └─ [Stage A: VoxLock INT8 Causal TSE Daemon (Rust + ORT)]
            inputs:  chunk (20-32 ms) + static owner.emb + recurrent state
            outputs: owner-only PCM chunk + updated state (~24 ms latency)
            └─ [Stage B: Existing Kotlin VAD + PreRoll + Barge-in Gate]
                 └─ [Stage C: Rust assemblyai-stream + Edge /turn]
                      (optional Stage D: CAM++ SV check on >= 1.0 s turns
                       as a zero-false-positive safety lock)
```

### Key Engineering Details for Snapdragon 8 Gen 2
1. **Run as a warm Rust daemon (`vocom-tse`) over a Unix socket**, identical to `paradee-tts-daemon` and `assemblyai-stream`:
   - Reuses `/data/local/tmp/lib/libonnxruntime.so` already deployed on `eb3cea7b`.
   - Keeps model weights and recurrent hidden states resident in RAM (zero cold-start).
   - Enable ONNX Runtime `XNNPACK` (or 2–4 big-core CPU threads pinned via `intra_op_num_threads`) and benchmark real-time factor (RTF) on device: target **RTF < 0.35** (i.e., <8 ms compute per 24 ms chunk).
2. **Enrollment workflow:**
   - One-time CLI command `vocom-tse enroll /path/to/owner_15s.wav /data/adb/vocom-secrets/owner.emb` (using VoxLock's enrollment ONNX model).
   - Record enrollment in the **same mic mode** (`VOICE_COMMUNICATION` + AEC/NS, and optionally a second profile for Bluetooth MeloBuds ANC) so acoustic transfer matches live capture.
3. **Bypass / Fallback safety:**
   - If `owner.emb` is absent or `vocom-tse` socket is unavailable, `LoopAndroid` passes raw mic frames straight through to VAD so the voice loop never bricks.
   - If `VoxLock` INT8 exceeds CPU/thermal budget on continuous 24/7 listening, **trigger TSE only while energy > low ambient floor** (e.g. `rms > 0.010`), keeping idle CPU near 0% while still isolating speech from frame 1 via the 300 ms `PreRollRing`.

---

## 4. Concrete Next Steps (Implementation Order)

1. **Benchmark `VoxLock` (`voxlock_chunk_int8.onnx`) on `eb3cea7b`:**
   - Download enrollment + INT8 chunk ONNX models from `arvazsiddiqui/voxlock` (Hugging Face / PyPI).
   - Run a small Rust ORT benchmark on `eb3cea7b` measuring ms/chunk, RAM, and SNR rejection on a 2-speaker test mix (owner + overlapping interferer + short `"Stop"` command).
2. **If RTF < 0.4 on Snapdragon 8 Gen 2:**
   - Build `vocom-tse` Rust daemon + wire into `LoopAndroid.kt` right ahead of `AdaptiveVad` / `AssemblyStream`.
3. **If RTF is too high for continuous running:**
   - Either gate `vocom-tse` on a low-threshold energy wake (`rms > 0.010` + 300 ms pre-roll) OR pair `sherpa-onnx` `CAM++` (for turns ≥ 0.8 s + conversation lock) with a smaller distilled causal TSE (`OpenSpeakerBeam-SS` / smaller `WeSep` `pBSRNN`).
