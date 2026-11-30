//! Engine bindings (SPEC.md §2 backends). P4 implements each; these carry
//! the deployment facts every backend must honor (measured on-device).

use vocom_core::{Asr, CancelToken, Llm, Result, Tts, Turn, VocomError};

/// Parakeet TDT transducer 110M (int8) via sherpa-onnx.
/// Model dir: `/data/local/tmp/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8`.
/// P4: streaming partials (OnlineRecognizer) for the ≤200 ms ASR budget;
/// input is 44.1 kHz mono and must be resampled to the model rate.
pub struct SherpaParakeet {
    pub model_dir: String,
}

impl Asr for SherpaParakeet {
    fn transcribe(&mut self, _pcm: &[i16], _rate: u32) -> Result<String> {
        Err(VocomError::NotImplemented("P4: sherpa-onnx streaming ASR"))
    }
}

/// Ling-3.0-tiny (7.89B MoE, ~1.3B active) served by llama.cpp at
/// `http://127.0.0.1:18081` (`--alias ling`, OpenAI-compatible).
/// Measured on-device: 24.1 t/s decode, 50.7 t/s prefill, 583 ms first
/// partial token. P4: token streaming + HTTP abort on CancelToken.
pub struct LlamaServer {
    pub base_url: String,
    pub model_alias: String,
}

impl Default for LlamaServer {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:18081".to_string(),
            model_alias: "ling".to_string(),
        }
    }
}

impl Llm for LlamaServer {
    fn generate(&mut self, _system: &str, _history: &[Turn], _cancel: &CancelToken) -> Result<String> {
        Err(VocomError::NotImplemented("P4: llama.cpp token streaming"))
    }
}

/// Supertonic v3 via MNN. Voice F1 (user-confirmed), 44.1 kHz out. The current
/// wrapper hardcodes an `<en>` wrap — multilingual needs
/// `vocom_edge/supertonic-language.patch`. P4: first-chunk synthesis for the
/// ≤150 ms first-audio budget.
pub struct SupertonicMnn {
    pub model_dir: String,
    pub voice: String,
}

impl Default for SupertonicMnn {
    fn default() -> Self {
        Self {
            model_dir: "/data/local/tmp/vocom-edge-tts".to_string(),
            voice: "F1".to_string(),
        }
    }
}

impl Tts for SupertonicMnn {
    fn synthesize(&mut self, _text: &str, _cancel: &CancelToken) -> Result<Vec<i16>> {
        Err(VocomError::NotImplemented("P4: MNN Supertonic chunked synthesis"))
    }
}
