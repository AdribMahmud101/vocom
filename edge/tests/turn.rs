#![cfg(unix)]

use std::{fs, os::unix::fs::PermissionsExt, process::Command};

#[test]
fn runs_the_engines_in_order_and_passes_text_without_a_shell() {
    let dir = std::env::temp_dir().join(format!("vocom-test-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for (name, contents) in [
        ("asr", "#!/bin/sh\nprintf 'hello from speech'\n"),
        ("llm", "#!/bin/sh\n[ \"$1\" = 'hello from speech' ] || exit 1\nprintf 'hello from model'\n"),
        ("tts", "#!/bin/sh\nread line\n[ \"$line\" = 'hello from model' ] || exit 1\nprintf 'wave' > \"$3\"\n"),
    ] {
        let path = dir.join(name);
        fs::write(&path, contents).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let output_path = dir.join("output.wav");
    let result = Command::new(env!("CARGO_BIN_EXE_vocom-turn"))
        .env("VOCOM_ASR_BIN", dir.join("asr"))
        .env("VOCOM_LLM_BIN", dir.join("llm"))
        .env("VOCOM_TTS_BIN", dir.join("tts"))
        .args(["models", "audio.wav", "tts-models", "F1"])
        .arg(&output_path)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(fs::read(&output_path).unwrap(), b"wave");
    fs::remove_dir_all(dir).unwrap();
}
