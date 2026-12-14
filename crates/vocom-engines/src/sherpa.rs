//! Pragmatic Parakeet adapter over the proven `vocom-asr` executable.

use std::{fs, path::Path, process::Command};

use vocom_core::{Asr, Result, VocomError};

use crate::{
    process::{binary_from_env, run_cancellable},
    wav::encode_wav,
};

pub const DEFAULT_PARAKEET_MODEL_DIR: &str =
    "/data/local/tmp/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8";

/// Parakeet TDT transducer 110M (int8) via sherpa-onnx.
///
/// The executable contract is exactly `vocom-asr MODEL_DIR WAV_FILE`. Set
/// `VOCOM_ASR_BIN` to `/data/local/tmp/vocom-edge/vocom-asr` on Android; without
/// the override the executable is resolved through `PATH`.
///
/// This is the proven offline recognizer, not yet in-process streaming ASR.
/// Input is encoded as mono PCM16 at the caller's rate; sherpa-onnx performs
/// its normal model resampling. P4 streaming partials require the native
/// `OnlineRecognizer` path documented in the `native_sherpa` module.
pub struct SherpaParakeet {
    pub model_dir: String,
}

impl Default for SherpaParakeet {
    fn default() -> Self {
        Self {
            model_dir: DEFAULT_PARAKEET_MODEL_DIR.into(),
        }
    }
}

impl Asr for SherpaParakeet {
    fn transcribe(&mut self, pcm: &[i16], rate: u32) -> Result<String> {
        let binary = binary_from_env("VOCOM_ASR_BIN", "vocom-asr");
        self.transcribe_using(pcm, rate, Path::new(&binary))
    }
}

impl SherpaParakeet {
    fn transcribe_using(&mut self, pcm: &[i16], rate: u32, binary: &Path) -> Result<String> {
        let wav = encode_wav(pcm, rate)?;
        let dir = tempfile::tempdir().map_err(|error| {
            VocomError::Engine(format!("could not create ASR temp dir: {error}"))
        })?;
        let input = dir.path().join("input.wav");
        fs::write(&input, wav)
            .map_err(|error| VocomError::Engine(format!("could not write ASR WAV: {error}")))?;

        // Exact proven CLI: vocom-asr MODEL_DIR WAV_FILE (no flags).
        let output = run_cancellable(
            Command::new(binary)
                .arg(&self.model_dir)
                .arg(&input)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped()),
            None,
            None, // The frozen Asr trait has no CancelToken parameter.
        )?;
        let text = String::from_utf8(output.stdout)
            .map_err(|error| VocomError::Engine(format!("ASR returned non-UTF-8 text: {error}")))?;
        Ok(text.trim().to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn invokes_the_exact_asr_cli_and_returns_stdout_text() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("vocom-asr");
        fs::write(
            &binary,
            "#!/bin/sh\n[ \"$#\" -eq 2 ] || exit 2\n[ \"$1\" = 'parakeet-model' ] || exit 3\n[ -f \"$2\" ] || exit 4\nprintf 'recognized speech\\n'\n",
        )
        .unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();

        let mut asr = SherpaParakeet {
            model_dir: "parakeet-model".into(),
        };
        let text = asr
            .transcribe_using(&[0, 100, -100], 44_100, &binary)
            .unwrap();
        assert_eq!(text, "recognized speech");
    }
}
