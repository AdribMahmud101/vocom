//! Engine adapters for the Vocom native SDK (SPEC.md §2).
//!
//! The frozen core traits return complete results. `LlamaServer` additionally
//! exposes an additive streaming API for first-token latency; ASR and TTS use
//! the proven on-device executables until their native bindings are ready.

mod llama;
mod process;
mod sherpa;
mod supertonic;
mod wav;

#[cfg(feature = "native-mnn")]
pub mod native_mnn;
#[cfg(feature = "native-sherpa")]
pub mod native_sherpa;

pub use llama::{LlamaServer, LlmStreamEvent, DEFAULT_SYSTEM_PROMPT};
pub use sherpa::{SherpaParakeet, DEFAULT_PARAKEET_MODEL_DIR};
pub use supertonic::{SupertonicMnn, DEFAULT_SUPERTONIC_MODEL_DIR, DEFAULT_SUPERTONIC_VOICE};
