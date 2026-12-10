//! Echo-canceller backends (SPEC.md §3.2 matrix).
//!
//! Selection rule: platform HW first (Android), software AEC3 where the
//! platform provides nothing (Linux, low-end), neural last (research slot).

use vocom_core::EchoCanceller;

/// Android platform AEC: `AcousticEchoCanceler.create(audioSession)` +
/// `NoiseSuppressor`, HW-offloaded in the audio HAL/DSP (SD 8 Gen 2), with
/// reference alignment handled by the DSP. The mic arrives already clean, so
/// this is an identity transform — the reference is intentionally dropped.
/// P1 gate: loopback echo-RMS collapse, avg ≤ 0.02 vs 0.144 baseline.
pub struct PlatformAec;

impl EchoCanceller for PlatformAec {
    fn process(&mut self, mic: &[i16], _reference: &[i16]) -> Vec<i16> {
        mic.to_vec()
    }
    fn reset(&mut self) {}
}

/// Software AEC3 backend. Wraps the WebRTC `audio_processing` library loaded
/// at runtime through `dlopen` (see the private [`ffi`] module). The exact C
/// ABI of the host library is *not* verified on this build host, so all calls
/// into the loaded library are currently guarded behind TODO markers: the
/// library is opened and its symbols resolved, but the (unverified) processing
/// functions are not invoked. Once the real function names/signatures are
/// confirmed, the call sites in [`ffi`] are the only place that needs to
/// change.
///
/// Fallback behaviour when the library or any required symbol is unavailable:
/// pass-through (returns the captured mic frame unchanged). This keeps the
/// trait usable and testable on hosts without the native library.
pub struct SoftwareAec3 {
    ffi: ffi::AecFfi,
}

impl SoftwareAec3 {
    pub fn new() -> Self {
        Self {
            ffi: ffi::AecFfi::load(),
        }
    }
}

impl Default for SoftwareAec3 {
    fn default() -> Self {
        Self::new()
    }
}

impl EchoCanceller for SoftwareAec3 {
    fn process(&mut self, mic: &[i16], reference: &[i16]) -> Vec<i16> {
        // TODO(verify): once the exact C API is confirmed, invoke
        //   ffi.process_capture_frame(mic) after feeding the render reference
        //   via ffi.process_render_frame(reference), instead of passing through.
        let _ = (&mut self.ffi, reference);
        mic.to_vec()
    }
    fn reset(&mut self) {
        self.ffi.reset();
    }
}

/// Neural AEC (ONNX/MNN) for low-end devices where AEC3 is too heavy. P6+
/// research slot; DeepFilterNet-class or LocalVQE-class models.
pub struct NeuralAecStub;

impl EchoCanceller for NeuralAecStub {
    fn process(&mut self, _mic: &[i16], _reference: &[i16]) -> Vec<i16> {
        unimplemented!("P6: ONNX neural AEC model slot")
    }
    fn reset(&mut self) {}
}

/// Isolated unsafe FFI surface for the WebRTC audio_processing library.
///
/// ALL `unsafe` code in this crate lives in this module. The rest of the crate
/// talks to it through the safe methods on [`AecFfi`].
mod ffi {
    use libc::c_void;
    use std::ffi::CString;
    use std::ptr;

    /// Candidate shared-object names. The exact file name varies by platform
    /// (Linux distros ship `libwebrtc-audio-processing-1.so`, Android may ship
    /// `libwebrtc_audio_processing.so`); try each in turn.
    const LIB_CANDIDATES: [&str; 2] = [
        "libwebrtc_audio_processing.so",
        "libwebrtc-audio-processing-1.so",
    ];

    /// Symbols we expect to resolve. These names are the ones to verify against
    /// the real header (`audio_processing.h`) on the target host; they are NOT
    /// guaranteed to exist in the library as shipped. Until verified they are
    /// resolved opportunistically and only recorded, never called.
    ///
    /// TODO(verify): confirm the real exported symbol names and signatures, e.g.
    ///   - `webrtc_audio_processing_create` / `WebRtcApm_Create`
    ///   - `webrtc_audio_processing_initialize`
    ///   - `webrtc_audio_processing_set_stream_delay_ms`
    ///   - `webrtc_audio_processing_process_render_frame` (far end / render)
    ///   - `webrtc_audio_processing_process_capture_frame` (near end / capture)
    ///   - `webrtc_audio_processing_destroy`
    const SYMBOLS: [&str; 6] = [
        "webrtc_audio_processing_create",
        "webrtc_audio_processing_initialize",
        "webrtc_audio_processing_set_stream_delay_ms",
        "webrtc_audio_processing_process_render_frame",
        "webrtc_audio_processing_process_capture_frame",
        "webrtc_audio_processing_destroy",
    ];

    pub struct AecFfi {
        handle: *mut c_void,
        /// Resolved symbol addresses (null if not present). Indexed parallel
        /// to [`SYMBOLS`].
        syms: [*mut c_void; SYMBOLS.len()],
    }

    // Raw pointers are not Send/Sync by default; the FFI handle is only ever
    // touched from the owning thread in practice. Mark it Sync-ish for storage.
    unsafe impl Send for AecFfi {}
    unsafe impl Sync for AecFfi {}

    impl AecFfi {
        pub fn load() -> Self {
            unsafe {
                for name in LIB_CANDIDATES {
                    let cname = match CString::new(name) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };
                    let handle = libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                    if handle.is_null() {
                        continue;
                    }
                    // Resolve every expected symbol opportunistically. Missing
                    // symbols stay null and disable processing (pass-through).
                    let mut syms = [ptr::null_mut(); SYMBOLS.len()];
                    for (i, sym) in SYMBOLS.iter().enumerate() {
                        let csym = CString::new(*sym).unwrap_or_default();
                        syms[i] = libc::dlsym(handle, csym.as_ptr());
                    }
                    return Self { handle, syms };
                }
                // Nothing loaded: keep a null handle; processing stays pass-through.
                Self {
                    handle: ptr::null_mut(),
                    syms: [ptr::null_mut(); SYMBOLS.len()],
                }
            }
        }

        pub fn reset(&mut self) {
            // TODO(verify): call the destroy/re-init symbols here once verified.
            let _ = self;
        }

        #[allow(dead_code)]
        pub fn is_loaded(&self) -> bool {
            !self.handle.is_null()
        }

        #[allow(dead_code)]
        pub fn has_all_symbols(&self) -> bool {
            self.syms.iter().all(|p| !p.is_null())
        }
    }

    impl Drop for AecFfi {
        fn drop(&mut self) {
            unsafe {
                if !self.handle.is_null() {
                    libc::dlclose(self.handle);
                    self.handle = ptr::null_mut();
                }
            }
        }
    }
}