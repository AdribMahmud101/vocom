#![cfg(feature = "asr")]

use std::process::Command;

#[test]
fn rejects_missing_model_directory() {
    let result = Command::new(env!("CARGO_BIN_EXE_vocom-asr"))
        .args([
            "/definitely/missing/vocom-model",
            "/definitely/missing/audio.wav",
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("missing model file"));
}
