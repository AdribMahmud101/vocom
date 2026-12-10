//! Linux audio host backed by `cpal` / ALSA (SPEC.md P5, PROVEN_CONTRACT.md §Audio I/O).
//!
//! Design notes:
//! * Capture and playback are **two independent streams**. Mic capture starts
//!   in [`CpalAudioHost::start`] and is never interrupted by playback or
//!   barge-in (full-duplex requirement).
//! * [`AudioHost::write_frames`] only *queues* PCM into a lock-protected ring.
//!   The output callback drains it in real time, so completion is naturally
//!   `dur_ms` later (the extra 250 ms on Android is a device-specific fudge;
//!   [`CpalAudioHost::completion_wait`] exposes it for hosts that need it).
//! * [`AudioHost::flush_playback`] is the mechanical barge-in stop: clears the
//!   queue and pauses the output stream immediately, well inside the 150 ms
//!   budget. A subsequent `write_frames` transparently resumes playback.
//! * [`CpalAudioHost::played_ms`] is the playback clock used for truncation
//!   math (the frozen `AudioHost` trait has no clock method; this is inherent).

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, SampleRate, Stream, StreamConfig};
use vocom_core::{AudioHost, Result, VocomError};

use crate::config::AudioConfig;

/// Maximum time `read_frame` waits for a full frame before padding with zeros.
const READ_TIMEOUT: Duration = Duration::from_millis(200);

#[derive(Default)]
struct Shared {
    mic: VecDeque<i16>,
    playback: VecDeque<i16>,
    /// Samples actually handed to the output callback (real playback clock).
    played_samples: u64,
    playing: bool,
    paused: bool,
    error: Option<String>,
}

/// Recover from a poisoned mutex instead of panicking on the audio threads.
fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Continuous-capture / stream-playback audio host for Linux (ALSA via cpal).
pub struct CpalAudioHost {
    cfg: AudioConfig,
    shared: Arc<Mutex<Shared>>,
    wake: Arc<Condvar>,
    input: Option<Stream>,
    output: Option<Stream>,
    started: bool,
}

impl CpalAudioHost {
    /// Create a host. Does not open devices until [`AudioHost::start`].
    pub fn new(cfg: AudioConfig) -> Self {
        Self {
            cfg,
            shared: Arc::new(Mutex::new(Shared::default())),
            wake: Arc::new(Condvar::new()),
            input: None,
            output: None,
            started: false,
        }
    }

    /// Playback position in ms (samples actually rendered by the output stream).
    pub fn played_ms(&self) -> u64 {
        lock(&self.shared).played_samples * 1000 / self.cfg.sample_rate as u64
    }

    /// Samples still queued for playback.
    pub fn queued_samples(&self) -> usize {
        lock(&self.shared).playback.len()
    }

    /// Contract completion delay for a buffer of `samples`: `dur_ms + 250`.
    pub fn completion_wait(&self, samples: usize) -> Duration {
        Duration::from_millis(self.cfg.samples_to_ms(samples) + 250)
    }

    /// The stream config mandated by the proven contract: mono i16 at the
    /// configured rate, with the device choosing its own buffer size.
    fn stream_config(&self) -> StreamConfig {
        StreamConfig {
            channels: 1,
            sample_rate: SampleRate(self.cfg.sample_rate),
            buffer_size: BufferSize::Default,
        }
    }
}

impl AudioHost for CpalAudioHost {
    fn start(&mut self) -> Result<()> {
        if self.started {
            return Ok(());
        }

        let config = self.stream_config();
        let host = cpal::default_host();

        let input_device = host
            .default_input_device()
            .ok_or_else(|| VocomError::Audio("no default input device (mic)".into()))?;
        let output_device = host
            .default_output_device()
            .ok_or_else(|| VocomError::Audio("no default output device (speaker)".into()))?;

        // --- capture: always on, independent of playback -------------------
        let in_shared = Arc::clone(&self.shared);
        let in_err_shared = Arc::clone(&self.shared);
        let in_wake = Arc::clone(&self.wake);
        let input = input_device
            .build_input_stream(
                &config,
                move |data: &[i16], _| {
                    if let Ok(mut sh) = in_shared.try_lock() {
                        sh.mic.extend(data.iter().copied());
                        // Bound memory if the consumer stalls (e.g. 2 s of audio).
                        let cap = 2 * 44_100;
                        if sh.mic.len() > cap {
                            let excess = sh.mic.len() - cap;
                            sh.mic.drain(..excess);
                        }
                    }
                    in_wake.notify_all();
                },
                move |err| {
                    // Never panic on the audio thread; surface on next call.
                    eprintln!("vocom-audio: capture error: {err}");
                    if let Ok(mut sh) = in_err_shared.try_lock() {
                        sh.error = Some(err.to_string());
                    }
                },
                None,
            )
            .map_err(|e| VocomError::Audio(format!("build input stream: {e}")))?;

        // --- playback: drags from the queue, zeros when idle or paused ------
        let out_shared = Arc::clone(&self.shared);
        let out_err_shared = Arc::clone(&self.shared);
        let out_wake = Arc::clone(&self.wake);
        let output = output_device
            .build_output_stream(
                &config,
                move |data: &mut [i16], _| {
                    if let Ok(mut sh) = out_shared.try_lock() {
                        if sh.playing && !sh.paused {
                            for sample in data.iter_mut() {
                                *sample = sh.playback.pop_front().unwrap_or(0);
                            }
                            sh.played_samples += data.len() as u64;
                            if sh.playback.is_empty() {
                                sh.playing = false;
                            }
                        } else {
                            data.fill(0);
                        }
                    } else {
                        data.fill(0);
                    }
                    out_wake.notify_all();
                },
                move |err| {
                    eprintln!("vocom-audio: playback error: {err}");
                    if let Ok(mut sh) = out_err_shared.try_lock() {
                        sh.error = Some(err.to_string());
                    }
                },
                None,
            )
            .map_err(|e| VocomError::Audio(format!("build output stream: {e}")))?;

        input
            .play()
            .map_err(|e| VocomError::Audio(format!("start capture: {e}")))?;
        output
            .play()
            .map_err(|e| VocomError::Audio(format!("start playback stream: {e}")))?;

        self.input = Some(input);
        self.output = Some(output);
        self.started = true;
        Ok(())
    }

    fn read_frame(&mut self) -> Result<Vec<i16>> {
        if !self.started {
            return Err(VocomError::Audio("host not started".into()));
        }
        let need = self.cfg.frame_samples();
        let deadline = Instant::now() + READ_TIMEOUT;

        let mut sh = lock(&self.shared);
        while sh.mic.len() < need && Instant::now() < deadline {
            let (next, _) = self
                .wake
                .wait_timeout(sh, READ_TIMEOUT)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            sh = next;
        }
        let mut frame = Vec::with_capacity(need);
        for _ in 0..need {
            frame.push(sh.mic.pop_front().unwrap_or(0));
        }
        let callback_error = sh.error.clone();
        drop(sh);
        match callback_error {
            Some(e) => Err(VocomError::Audio(format!("audio callback error: {e}"))),
            None => Ok(frame),
        }
    }

    fn write_frames(&mut self, pcm: &[i16]) -> Result<()> {
        if !self.started {
            return Err(VocomError::Audio("host not started".into()));
        }
        if pcm.is_empty() {
            return Ok(());
        }
        let mut sh = lock(&self.shared);
        sh.playback.extend(pcm.iter().copied());
        sh.playing = true;
        sh.paused = false;
        drop(sh);
        self.wake.notify_all();

        // Resume after a flush (barge-in) by restarting the stream. Calling
        // play() on an already playing stream is a no-op in cpal.
        if let Some(output) = &self.output {
            output
                .play()
                .map_err(|e| VocomError::Audio(format!("resume playback: {e}")))?;
        }
        Ok(())
    }

    fn flush_playback(&mut self) -> Result<()> {
        {
            let mut sh = lock(&self.shared);
            sh.playback.clear();
            sh.playing = false;
            sh.paused = true;
            // played_samples is deliberately preserved: it is the played-text
            // truncation clock, not a queue position.
        }
        self.wake.notify_all();
        if let Some(output) = &self.output {
            output
                .pause()
                .map_err(|e| VocomError::Audio(format!("pause playback: {e}")))?;
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        // Dropping a cpal Stream stops it; pause first for a clean hardware stop.
        if let Some(input) = self.input.take() {
            let _ = input.pause();
        }
        if let Some(output) = self.output.take() {
            let _ = output.pause();
        }
        let mut sh = lock(&self.shared);
        sh.mic.clear();
        sh.playback.clear();
        sh.playing = false;
        sh.paused = true;
        self.started = false;
        Ok(())
    }
}
