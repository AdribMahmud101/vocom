//! Native sherpa-onnx C API seam (feature `native-sherpa`).
//!
//! # Documented TODO — intentionally not bound yet
//!
//! The production path should `dlopen("libsherpa-onnx-c-api.so", RTLD_NOW |
//! RTLD_LOCAL)` (resolved from the Android app's native-library directory or
//! `LD_LIBRARY_PATH`) and `dlsym` the version-matched C API. The intended model
//! is [`PARAKEET_MODEL_DIR`], with `encoder.int8.onnx`, `decoder.int8.onnx`,
//! `joiner.int8.onnx`, and `tokens.txt`.
//!
//! TODO(P4-native): bind `SherpaOnnxCreateOfflineRecognizer` for the final
//! offline pass and the matching online recognizer/stream functions for 20 ms
//! partials; feed 44.1 kHz mono frames and let sherpa resample to 16 kHz. Own
//! every recognizer, stream, and returned result with RAII and destroy them on
//! cancellation/reset. Keep the proven `vocom-asr` subprocess as a fallback.
//!
//! No native symbols are linked or called by this sketch.

pub const C_API_LIBRARY: &str = "libsherpa-onnx-c-api.so";
pub const PARAKEET_MODEL_DIR: &str =
    "/data/local/tmp/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8";

pub fn load_native_backend() -> vocom_core::Result<()> {
    Err(vocom_core::VocomError::NotImplemented(
        "native sherpa-onnx C API binding; use the vocom-asr subprocess adapter",
    ))
}
