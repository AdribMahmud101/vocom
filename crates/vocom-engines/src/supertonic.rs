//! Pragmatic Supertonic v3 adapter over the proven `vocom-tts` executable.

use std::{
    fs,
    path::Path,
    process::{Command, Stdio},
};

use vocom_core::{CancelToken, Result, Tts, VocomError, DEFAULT_RATE};

use crate::{
    process::{binary_from_env, run_cancellable},
    wav::decode_wav,
};

pub const DEFAULT_SUPERTONIC_MODEL_DIR: &str = "/data/local/tmp/vocom-edge-tts";
pub const DEFAULT_SUPERTONIC_VOICE: &str = "F1";
const MAX_TEXT_BYTES: usize = 4096;

/// Supertonic v3 via MNN. Voice F1 is the user-confirmed default.
///
/// The executable contract is exactly `vocom-tts MODEL_DIR VOICE OUTPUT_WAV`,
/// with 1..=4096 bytes of UTF-8 text on stdin and no stdout payload. Set
/// `VOCOM_TTS_BIN` to `/data/local/tmp/vocom-edge/vocom-tts` on Android;
/// without the override the executable is resolved through `PATH`.
///
/// The proven wrapper already normalizes and wraps all text in `<en>...</en>`.
/// This adapter therefore passes text through unchanged. It returns full PCM,
/// as required by the frozen [`Tts`] trait; first-chunk synthesis requires the
/// native MNN path documented in the `native_mnn` module.
pub struct SupertonicMnn {
    pub model_dir: String,
    pub voice: String,
}

impl Default for SupertonicMnn {
    fn default() -> Self {
        Self {
            model_dir: DEFAULT_SUPERTONIC_MODEL_DIR.into(),
            voice: DEFAULT_SUPERTONIC_VOICE.into(),
        }
    }
}

impl Tts for SupertonicMnn {
    fn synthesize(&mut self, text: &str, cancel: &CancelToken) -> Result<Vec<i16>> {
        let binary = binary_from_env("VOCOM_TTS_BIN", "vocom-tts");
        self.synthesize_using(text, cancel, Path::new(&binary))
    }
}

impl SupertonicMnn {
    fn synthesize_using(
        &mut self,
        text: &str,
        cancel: &CancelToken,
        binary: &Path,
    ) -> Result<Vec<i16>> {
        if cancel.is_cancelled() {
            return Err(VocomError::Cancelled);
        }
        let bytes = text.as_bytes();
        if bytes.is_empty() || bytes.len() > MAX_TEXT_BYTES {
            return Err(VocomError::Config(format!(
                "TTS text must contain 1..={MAX_TEXT_BYTES} UTF-8 bytes"
            )));
        }

        let dir = tempfile::tempdir().map_err(|error| {
            VocomError::Engine(format!("could not create TTS temp dir: {error}"))
        })?;
        let output_path = dir.path().join("output.wav");

        // Exact proven CLI: vocom-tts MODEL_DIR VOICE OUTPUT.wav. Text is sent
        // verbatim on stdin; adding an <en> wrapper here would double-wrap it.
        let output = run_cancellable(
            Command::new(binary)
                .arg(&self.model_dir)
                .arg(&self.voice)
                .arg(&output_path)
                .stdout(Stdio::null())
                .stderr(Stdio::piped()),
            Some(bytes),
            Some(cancel),
        )?;
        // Keep diagnostics available to the OS until the child has been reaped.
        drop(output);

        let wav = fs::read(&output_path)
            .map_err(|error| VocomError::Engine(format!("could not read TTS WAV: {error}")))?;
        let wave = decode_wav(&wav)?;
        if wave.rate != DEFAULT_RATE {
            return Err(VocomError::Engine(format!(
                "Supertonic returned {} Hz PCM; expected {} Hz",
                wave.rate, DEFAULT_RATE
            )));
        }
        if wave.samples.is_empty() {
            return Err(VocomError::Engine("Supertonic returned empty PCM".into()));
        }
        Ok(wave.samples)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn shell_octal(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("\\{byte:03o}")).collect()
    }

    #[test]
    fn invokes_the_exact_tts_cli_and_passes_text_unwrapped() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("vocom-tts");
        let wav = crate::wav::encode_wav(&[-1234, 0, 2345], DEFAULT_RATE).unwrap();
        let capture = dir.path().join("captured.stdin");
        let script = format!(
            "#!/bin/sh\n[ \"$#\" -eq 3 ] || exit 2\n[ \"$1\" = 'supertonic-model' ] || exit 3\n[ \"$2\" = 'F1' ] || exit 4\ncat > '{}'\nprintf '{}' > \"$3\"\n",
            capture.display(),
            shell_octal(&wav),
        );
        fs::write(&binary, script).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();

        let mut tts = SupertonicMnn {
            model_dir: "supertonic-model".into(),
            voice: "F1".into(),
        };
        let pcm = tts
            .synthesize_using("Hello, world.", &CancelToken::new(), &binary)
            .unwrap();
        assert_eq!(pcm, vec![-1234, 0, 2345]);
        assert_eq!(fs::read(capture).unwrap(), b"Hello, world.");
    }

    #[test]
    fn validates_the_wrapper_text_limit_and_pre_cancellation() {
        let mut tts = SupertonicMnn::default();
        let cancel = CancelToken::new();
        assert!(matches!(
            tts.synthesize("", &cancel),
            Err(VocomError::Config(_))
        ));
        let too_long = "x".repeat(MAX_TEXT_BYTES + 1);
        assert!(matches!(
            tts.synthesize(&too_long, &cancel),
            Err(VocomError::Config(_))
        ));
        cancel.cancel();
        assert!(matches!(
            tts.synthesize("hello", &cancel),
            Err(VocomError::Cancelled)
        ));
    }
}
