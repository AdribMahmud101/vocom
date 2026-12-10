//! Adaptive VAD + turn capture, ported 1:1 from the proven on-device
//! HeadlessVoice loop. Every constant below was validated on real hardware
//! (SPEC.md §3.4).

use crate::traits::{Vad, VadEvent};

#[derive(Clone, Debug)]
pub struct TurnConfig {
    /// Minimum speech before a turn can end (proven).
    pub min_speech_ms: u32,
    /// Silence that ends a turn (proven quiet-gate value; tunable for the
    /// sub-800 ms budget).
    pub silence_ms: u32,
    /// Hard cap on one utterance.
    pub max_speech_ms: u32,
    /// Pre-roll kept before speech start so first phonemes survive (P2).
    pub pre_roll_ms: u32,
    /// Consecutive loud frames before SpeechStart is confirmed.
    pub speech_confirm_frames: u32,
    /// Absolute minimum speech threshold.
    pub speech_floor: f64,
    /// Speech threshold = max(speech_floor, noise × speech_factor).
    pub speech_factor: f64,
    /// Silence threshold = max(0.02, noise × silence_factor).
    pub silence_factor: f64,
    /// Noise-floor clamp bounds (proven).
    pub noise_floor_min: f64,
    pub noise_floor_max: f64,
    /// Initial noise estimate — 0.02 proven: prevents startup false-triggers
    /// while ambient settles (the bug that produced phantom 500s).
    pub init_noise: f64,
}

impl Default for TurnConfig {
    fn default() -> Self {
        Self {
            min_speech_ms: 170,
            silence_ms: 700,
            max_speech_ms: 15_000,
            pre_roll_ms: 80,
            speech_confirm_frames: 3,
            speech_floor: 0.045,
            speech_factor: 5.0,
            silence_factor: 3.0,
            noise_floor_min: 0.002,
            noise_floor_max: 0.03,
            init_noise: 0.02,
        }
    }
}

pub struct AdaptiveVad {
    cfg: TurnConfig,
    frame_ms: u32,
    noise: f64,
    speaking: bool,
    speech_ms: u32,
    silent_ms: u32,
    above: u32,
}

impl AdaptiveVad {
    pub fn new(cfg: TurnConfig, frame_ms: u32) -> Self {
        Self {
            noise: cfg.init_noise,
            cfg,
            frame_ms,
            speaking: false,
            speech_ms: 0,
            silent_ms: 0,
            above: 0,
        }
    }

    fn rms(pcm: &[i16]) -> f64 {
        if pcm.is_empty() {
            return 0.0;
        }
        let sum: f64 = pcm
            .iter()
            .map(|&x| (x as f64 / 32768.0).powi(2))
            .sum();
        (sum / pcm.len() as f64).sqrt()
    }

    /// Per-frame loudness opinion used while the agent speaks (barge-in
    /// detection runs on the AEC-cleaned stream, SPEC.md §3.3).
    pub fn frame_is_loud(&self, pcm: &[i16]) -> bool {
        let r = Self::rms(pcm);
        r > (self.cfg.speech_factor * self.noise).max(self.cfg.speech_floor)
    }

    /// Silence threshold used by the proven quiet-gate re-arm:
    /// `max(0.02, noise * 3)` (PROVEN_CONTRACT.md).
    pub fn silence_threshold(&self) -> f64 {
        (self.cfg.silence_factor * self.noise).max(0.02)
    }

    /// True if the frame's RMS is below the quiet-gate threshold.
    pub fn is_quiet(&self, pcm: &[i16]) -> bool {
        Self::rms(pcm) < self.silence_threshold()
    }
}

impl Vad for AdaptiveVad {
    fn feed(&mut self, pcm: &[i16]) -> VadEvent {
        let r = Self::rms(pcm);
        if !self.speaking {
            let threshold = (self.cfg.speech_factor * self.noise).max(self.cfg.speech_floor);
            if r > threshold {
                self.above += 1;
                if self.above >= self.cfg.speech_confirm_frames {
                    self.speaking = true;
                    self.above = 0;
                    self.speech_ms = 0;
                    self.silent_ms = 0;
                    return VadEvent::SpeechStart;
                }
            } else {
                self.above = 0;
            }
            // Idle: adapt the noise floor slowly (proven 0.99/0.01 blend).
            self.noise = (self.noise * 0.99 + r * 0.01)
                .clamp(self.cfg.noise_floor_min, self.cfg.noise_floor_max);
            VadEvent::None
        } else {
            self.speech_ms += self.frame_ms;
            let silence_threshold = (self.cfg.silence_factor * self.noise).max(0.02);
            if r > silence_threshold {
                self.silent_ms = 0;
            } else {
                self.silent_ms += self.frame_ms;
            }
            let min_ok = self.speech_ms >= self.cfg.min_speech_ms;
            if (self.silent_ms >= self.cfg.silence_ms && min_ok)
                || self.speech_ms >= self.cfg.max_speech_ms
            {
                self.speaking = false;
                self.silent_ms = 0;
                return VadEvent::SpeechEnd;
            }
            VadEvent::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_vad_full_turn() {
        let mut v = AdaptiveVad::new(TurnConfig::default(), 20);
        let silence = vec![0i16; 882];
        let loud = vec![9000i16; 882];

        // 60 idle frames: ambient settles, no false trigger (init_noise=0.02).
        for _ in 0..60 {
            assert_eq!(v.feed(&silence), VadEvent::None);
        }
        // 3-frame confirmation.
        assert_eq!(v.feed(&loud), VadEvent::None);
        assert_eq!(v.feed(&loud), VadEvent::None);
        assert_eq!(v.feed(&loud), VadEvent::SpeechStart);
        // 200 ms speech (≥ min_speech 170).
        for _ in 0..10 {
            assert_eq!(v.feed(&loud), VadEvent::None);
        }
        // 700 ms silence ends the turn.
        let mut ended = false;
        for _ in 0..40 {
            if v.feed(&silence) == VadEvent::SpeechEnd {
                ended = true;
            }
        }
        assert!(ended);
    }
}
