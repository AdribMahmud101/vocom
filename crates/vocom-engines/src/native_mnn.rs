//! Native MNN/Supertonic seam (feature `native-mnn`).
//!
//! # Documented TODO — intentionally not bound yet
//!
//! The Android deployment uses `libMNN_Express.so` and `libMNN.so` from
//! `/data/local/tmp/lib`, with Supertonic v3 files under
//! [`SUPERTONIC_MODEL_DIR`] (`config.json` plus `mnn_models/`). The current
//! subprocess model directory, `/data/local/tmp/vocom-edge-tts`, links to those
//! same files.
//!
//! TODO(P4-native): do not `dlsym` MNN's C++ symbols directly across compiler
//! ABIs. Build a tiny C ABI shim against the exact MNN/Supertonic headers,
//! export create/process/destroy functions, then `dlopen` that shim and the MNN
//! libraries with `RTLD_NOW | RTLD_LOCAL`. The shim must preserve the proven
//! `<en>...</en>` normalization, return mono PCM16 at 44.1 kHz, and support
//! incremental text chunks plus cancellation for the first-audio latency goal.
//!
//! No native symbols are linked or called by this sketch.

pub const MNN_EXPRESS_LIBRARY: &str = "libMNN_Express.so";
pub const MNN_LIBRARY: &str = "libMNN.so";
pub const SUPERTONIC_MODEL_DIR: &str = "/data/local/tmp/models/supertonic_v3";

pub fn load_native_backend() -> vocom_core::Result<()> {
    Err(vocom_core::VocomError::NotImplemented(
        "native MNN Supertonic binding; use the vocom-tts subprocess adapter",
    ))
}
