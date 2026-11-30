//! Portable voice pipeline core — the speech-core-style orchestration layer.
//!
//! Dependency rule (SPEC.md §2): this crate depends on NOTHING platform- or
//! engine-specific. Engines, AEC backends and audio hosts implement the traits
//! declared here (dependency inversion).

pub mod bargein;
pub mod error;
pub mod frames;
pub mod pipeline;
pub mod traits;
pub mod turn;

pub use bargein::{truncate_played_text, BargeinConfig, BargeinDecision, BargeinTracker};
pub use error::{Result, VocomError};
pub use frames::{Control, Event, Frame, State, DEFAULT_RATE, FRAME_MS};
pub use pipeline::{Pipeline, PipelineConfig};
pub use traits::{Asr, AudioHost, CancelToken, EchoCanceller, Llm, Tts, Turn, Vad, VadEvent};
pub use turn::{AdaptiveVad, TurnConfig};
