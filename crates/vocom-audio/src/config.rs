//! JSON-driven audio configuration (SPEC.md §4, `audio: { rate, frame_ms }`).
//!
//! The field names mirror the `audio` block of the C-ABI VoiceConfig JSON.
//! `sample_rate` also accepts the JSON key `rate` (the spelling used by the
//! measured headless loop and SPEC.md §4).

use serde::{Deserialize, Serialize};
use vocom_core::{Result, VocomError};

/// Audio host settings shared by the Linux (cpal) and Android (JNI) hosts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioConfig {
    /// Capture/playback rate in Hz. Proven device rate: 44_100.
    #[serde(alias = "rate")]
    pub sample_rate: u32,
    /// Mic frame length in milliseconds. Proven value: 20 (882 samples @44.1k).
    pub frame_ms: u32,
    /// Attach platform HW AEC (`AcousticEchoCanceler` + `NoiseSuppressor`)
    /// to the capture audio session. Android only; ignored on Linux where
    /// the software AEC3 backend in `vocom-aec` is used instead.
    #[serde(default)]
    pub platform_aec: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            frame_ms: 20,
            platform_aec: false,
        }
    }
}

impl AudioConfig {
    /// Parse an `audio` JSON block, e.g. `{"rate":44100,"frame_ms":20,"platform_aec":true}`.
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|e| VocomError::Config(format!("audio config: {e}")))
    }

    /// Number of i16 samples in one mic frame (44100 * 20 / 1000 = 882).
    pub fn frame_samples(&self) -> usize {
        (self.sample_rate as usize)
            .saturating_mul(self.frame_ms as usize)
            / 1000
    }

    /// Milliseconds represented by `samples` samples at the configured rate.
    pub fn samples_to_ms(&self, samples: usize) -> u64 {
        (samples as u64) * 1000 / (self.sample_rate as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_proven_contract() {
        let c = AudioConfig::default();
        assert_eq!(c.sample_rate, 44_100);
        assert_eq!(c.frame_ms, 20);
        assert!(!c.platform_aec);
        assert_eq!(c.frame_samples(), 882);
    }

    #[test]
    fn json_accepts_rate_alias_and_aec_flag() {
        let c = AudioConfig::from_json(r#"{"rate":48000,"frame_ms":20,"platform_aec":true}"#)
            .expect("valid config");
        assert_eq!(c.sample_rate, 48_000);
        assert_eq!(c.frame_samples(), 960);
        assert!(c.platform_aec);
    }

    #[test]
    fn malformed_json_is_config_error() {
        assert!(AudioConfig::from_json("{nope").is_err());
    }
}
