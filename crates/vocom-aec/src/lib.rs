//! Echo-canceller backends (SPEC.md §3.2 matrix).
//!
//! Selection rule: platform HW first (Android), software AEC3 where the
//! platform provides nothing (Linux, low-end), neural last (research slot).

use vocom_core::EchoCanceller;

/// Android platform AEC: `AcousticEchoCanceler.create(audioSession)` +
/// `NoiseSuppressor`, HW-offloaded in the audio HAL/DSP (SD 8 Gen 2), with
/// reference alignment handled by the DSP. The mic arrives already clean, so
/// this is an identity transform — the reference is intentionally dropped.
/// P1 gate: loopback echo-RMS collapse, avg ≤ 0.02 vs 0.144 baseline.
pub struct PlatformAec;

impl EchoCanceller for PlatformAec {
    fn process(&mut self, mic: &[i16], _reference: &[i16]) -> Vec<i16> {
        mic.to_vec()
    }
    fn reset(&mut self) {}
}

/// Software AEC3 via the `webrtc-audio-processing` crate — sample-aligned
/// playback reference; default on Linux and on devices without HW AEC. P5.
pub struct SoftwareAec3;

impl EchoCanceller for SoftwareAec3 {
    fn process(&mut self, _mic: &[i16], _reference: &[i16]) -> Vec<i16> {
        unimplemented!("P5: bind webrtc-audio-processing AEC3 with sample-aligned reference")
    }
    fn reset(&mut self) {}
}

/// Neural AEC (ONNX/MNN) for low-end devices where AEC3 is too heavy. P6+
/// research slot; DeepFilterNet-class or LocalVQE-class models.
pub struct NeuralAecStub;

impl EchoCanceller for NeuralAecStub {
    fn process(&mut self, _mic: &[i16], _reference: &[i16]) -> Vec<i16> {
        unimplemented!("P6: ONNX neural AEC model slot")
    }
    fn reset(&mut self) {}
}
