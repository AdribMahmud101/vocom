//! Engine and host traits (dependency-inversion seam, SPEC.md §2).

use crate::error::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Cancellation token threaded through every long-running call: LLM
/// generation, TTS synthesis, tool execution (SPEC.md §3.6).
///
/// Internally shared via `Arc` so clones observe the same cancelled flag
/// (hosts obtain a clone to cancel an in-flight turn).
#[derive(Default, Debug)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl Clone for CancelToken {
    fn clone(&self) -> Self {
        Self {
            cancelled: Arc::clone(&self.cancelled),
        }
    }
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// One completed exchange, used as LLM context. On interruption the assistant
/// side is truncated to what was actually played
/// ([`crate::truncate_played_text`]).
#[derive(Clone, Debug, Default)]
pub struct Turn {
    pub user: String,
    pub assistant: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadEvent {
    None,
    SpeechStart,
    SpeechEnd,
}

/// Voice activity detection on post-AEC mono frames.
pub trait Vad {
    fn feed(&mut self, pcm: &[i16]) -> VadEvent;
}

/// ASR. P4 adds streaming partials; `transcribe` finalizes a captured turn.
pub trait Asr {
    fn transcribe(&mut self, pcm: &[i16], rate: u32) -> Result<String>;
}

pub trait Llm {
    fn generate(&mut self, system: &str, history: &[Turn], cancel: &CancelToken) -> Result<String>;
}

/// Returns full PCM; P4 moves to chunked synthesis (first-chunk latency).
pub trait Tts {
    fn synthesize(&mut self, text: &str, cancel: &CancelToken) -> Result<Vec<i16>>;
}

/// Removes the far end (our own TTS output) from mic PCM. `reference` is the
/// sample-aligned playback stream (SPEC.md §3.2 matrix).
pub trait EchoCanceller {
    fn process(&mut self, mic: &[i16], reference: &[i16]) -> Vec<i16>;
    fn reset(&mut self);
}

/// Platform audio host: mic capture + speaker playback + immediate flush.
/// The playback clock (`played_ms`) reported by the host drives barge-in
/// truncation math.
pub trait AudioHost {
    fn start(&mut self) -> Result<()>;
    /// One FRAME_MS mic frame (post platform-HW-AEC if the device provides it).
    fn read_frame(&mut self) -> Result<Vec<i16>>;
    /// Speaker PCM; hosts must expose the same buffer to the EchoCanceller
    /// as reference.
    fn write_frames(&mut self, pcm: &[i16]) -> Result<()>;
    /// Stop playback within the barge-in budget (AudioTrack pause+flush).
    fn flush_playback(&mut self) -> Result<()>;
    fn stop(&mut self) -> Result<()>;
}
