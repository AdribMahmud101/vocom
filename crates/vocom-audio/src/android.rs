//! Android audio host: thin Rust wrapper over the JNI C bridge in `../jni/`.
//!
//! The bridge implements the measured HeadlessVoice contract directly against
//! `AudioRecord` / `AudioTrack` (PROVEN_CONTRACT.md §Audio I/O). This module is
//! `#[cfg(target_os = "android")]`; it is intentionally excluded from the host
//! `cargo check` gate. `jni/README.md` documents the NDK build of the companion
//! `libvocom_audio_jni.so` this module links against.

use std::ffi::c_void;
use std::ptr;
use std::time::Duration;

use vocom_core::{AudioHost, Result, VocomError};

use crate::config::AudioConfig;

#[link(name = "vocom_audio_jni")]
extern "C" {
    fn vocom_audio_init(
        vm: *mut c_void,
        context: *mut c_void,
        sample_rate: i32,
        frame_ms: i32,
        platform_aec: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn vocom_audio_start(handle: *mut c_void) -> i32;
    /// Blocking read of `count` i16 samples; returns count or negative on error.
    fn vocom_audio_read_frame(handle: *mut c_void, out: *mut i16, count: i32) -> i32;
    /// Queue `samples` i16 samples (write only queues); returns count or negative.
    fn vocom_audio_write(handle: *mut c_void, pcm: *const i16, samples: i32) -> i32;
    fn vocom_audio_play(handle: *mut c_void) -> i32;
    fn vocom_audio_pause(handle: *mut c_void) -> i32;
    /// Mechanical barge-in stop: `AudioTrack.pause()` + `flush()` immediately.
    fn vocom_audio_flush(handle: *mut c_void) -> i32;
    /// Playback clock (ms) used for played-text truncation math.
    fn vocom_audio_position_ms(handle: *mut c_void) -> i64;
    fn vocom_audio_stop(handle: *mut c_void) -> i32;
    fn vocom_audio_destroy(handle: *mut c_void);
}

/// Android `AudioRecord`/`AudioTrack` host implementing the frozen `AudioHost`
/// trait. Construct from a JNI-attached thread; pass the process `JavaVM*` and
/// (optionally) a `Context` for `AudioManager.STREAM_MUSIC` initialization.
pub struct JniAudioHost {
    handle: *mut c_void,
    cfg: AudioConfig,
    started: bool,
}

impl JniAudioHost {
    /// `vm` is a `JavaVM*`, `context` a JNI `jobject` (may be null in a headless
    /// `app_process` service; then STREAM_MUSIC max is best-effort).
    ///
    /// # Safety
    /// The pointers must be valid JNI references for the process lifetime.
    pub unsafe fn new(vm: *mut c_void, context: *mut c_void, cfg: AudioConfig) -> Result<Self> {
        let mut handle: *mut c_void = ptr::null_mut();
        let rc = vocom_audio_init(
            vm,
            context,
            cfg.sample_rate as i32,
            cfg.frame_ms as i32,
            cfg.platform_aec as i32,
            &mut handle,
        );
        if rc != 0 || handle.is_null() {
            return Err(VocomError::Audio(format!(
                "AudioRecord/AudioTrack init failed (rc={rc})"
            )));
        }
        Ok(Self {
            handle,
            cfg,
            started: false,
        })
    }

    /// Playback clock in ms (estimated from samples accepted by `write()`;
    /// completion is `dur_ms + 250` per the measured contract).
    pub fn played_ms(&self) -> u64 {
        unsafe { vocom_audio_position_ms(self.handle).max(0) as u64 }
    }

    /// Contract completion delay: `dur_ms + 250`. A play routine must wait at
    /// least this long before reporting completion or replies get truncated.
    pub fn completion_wait(&self, samples: usize) -> Duration {
        Duration::from_millis(self.cfg.samples_to_ms(samples) + 250)
    }

    /// Resume playback after a barge-in backchannel (`Event::ResumePlayback`).
    pub fn resume(&self) -> Result<()> {
        if unsafe { vocom_audio_play(self.handle) } < 0 {
            Err(VocomError::Audio("AudioTrack.play failed".into()))
        } else {
            Ok(())
        }
    }

    /// Pause playback without flushing (semantic decision window).
    pub fn pause(&self) -> Result<()> {
        if unsafe { vocom_audio_pause(self.handle) } < 0 {
            Err(VocomError::Audio("AudioTrack.pause failed".into()))
        } else {
            Ok(())
        }
    }
}

impl AudioHost for JniAudioHost {
    fn start(&mut self) -> Result<()> {
        if self.started {
            return Ok(());
        }
        if unsafe { vocom_audio_start(self.handle) } < 0 {
            return Err(VocomError::Audio("AudioRecord.startRecording failed".into()));
        }
        self.started = true;
        Ok(())
    }

    fn read_frame(&mut self) -> Result<Vec<i16>> {
        if !self.started {
            return Err(VocomError::Audio("host not started".into()));
        }
        let need = self.cfg.frame_samples();
        let mut frame = vec![0i16; need];
        let got = unsafe { vocom_audio_read_frame(self.handle, frame.as_mut_ptr(), need as i32) };
        if got < 0 {
            return Err(VocomError::Audio("AudioRecord.read failed".into()));
        }
        frame.truncate(got as usize);
        frame.resize(need, 0); // defensive pad; bridge normally fills exactly
        Ok(frame)
    }

    fn write_frames(&mut self, pcm: &[i16]) -> Result<()> {
        let mut written = 0usize;
        while written < pcm.len() {
            let chunk = &pcm[written..];
            let n = unsafe {
                vocom_audio_write(
                    self.handle,
                    chunk.as_ptr(),
                    chunk.len().min(i32::MAX as usize) as i32,
                )
            };
            if n <= 0 {
                return Err(VocomError::Audio("AudioTrack.write failed".into()));
            }
            written += n as usize;
        }
        Ok(())
    }

    fn flush_playback(&mut self) -> Result<()> {
        // pause()+flush() in one bridge call: mechanical barge-in stop.
        if unsafe { vocom_audio_flush(self.handle) } < 0 {
            Err(VocomError::Audio("AudioTrack.flush failed".into()))
        } else {
            Ok(())
        }
    }

    fn stop(&mut self) -> Result<()> {
        let rc = unsafe { vocom_audio_stop(self.handle) };
        self.started = false;
        if rc < 0 {
            Err(VocomError::Audio("audio stop failed".into()))
        } else {
            Ok(())
        }
    }
}

impl Drop for JniAudioHost {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { vocom_audio_destroy(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}
