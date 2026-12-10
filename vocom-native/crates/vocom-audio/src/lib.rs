//! Platform audio hosts (SPEC.md §5).
//!
//! # Android contract (proven on-device by the HeadlessVoice loop)
//! * capture : `AudioRecord` 44.1 kHz mono 16-bit, 20 ms frames, with
//!   `AcousticEchoCanceler` + `NoiseSuppressor` attached via audiofx
//!   (platform HW AEC — see vocom-aec `PlatformAec`).
//! * playback: `AudioTrack` MODE_STREAM, USAGE_MEDIA / CONTENT_TYPE_SPEECH.
//!   CRITICAL (bug that ate replies): `write()` only queues — the host MUST
//!   wait `durMs + 250` before `stop()`, or the reply is discarded.
//! * flush   : `pause() + flush()` — the mechanical barge-in stop, must land
//!   inside the <150 ms budget (P3 gate measures this).
//! * clock   : the host reports `played_ms` to the pipeline every frame for
//!   barge-in truncation math (the frozen `AudioHost` trait has no clock
//!   method, so concrete hosts expose `played_ms()` as an inherent method).
//!
//! The Linux host ([`CpalAudioHost`]) mirrors this with two cpal/ALSA streams:
//! capture runs continuously while playback drains a queue; barge-in clears
//! the queue and pauses the output stream. See [`AudioConfig`] for the
//! JSON-driven `audio: { rate, frame_ms, platform_aec }` settings.

mod config;

pub use config::AudioConfig;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::CpalAudioHost;

#[cfg(target_os = "android")]
mod android;
#[cfg(target_os = "android")]
pub use android::JniAudioHost;

use vocom_core::{AudioHost, Result};

/// Offline host for tests and examples: silence in, audio discarded.
pub struct StubAudioHost;

impl AudioHost for StubAudioHost {
    fn start(&mut self) -> Result<()> {
        Ok(())
    }
    fn read_frame(&mut self) -> Result<Vec<i16>> {
        Ok(vec![0; 44_100 * 20 / 1000])
    }
    fn write_frames(&mut self, _pcm: &[i16]) -> Result<()> {
        Ok(())
    }
    fn flush_playback(&mut self) -> Result<()> {
        Ok(())
    }
    fn stop(&mut self) -> Result<()> {
        Ok(())
    }
}
