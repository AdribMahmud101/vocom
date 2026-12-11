use std::{
    env,
    io::Write,
    process::{Command, ExitCode, Stdio},
};

fn binary(key: &str, fallback: &str) -> String {
    env::var(key).unwrap_or_else(|_| fallback.into())
}

fn checked_text(command: &mut Command, name: &str) -> Result<String, Box<dyn std::error::Error>> {
    let result = command.output()?;
    if !result.status.success() {
        return Err(format!("{name} failed: {}", String::from_utf8_lossy(&result.stderr)).into());
    }
    let text = String::from_utf8(result.stdout)?.trim().to_owned();
    if text.is_empty() {
        return Err(format!("{name} returned no text").into());
    }
    Ok(text)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 5 {
        return Err("usage: vocom-turn ASR_MODEL WAV TTS_MODEL VOICE OUTPUT_WAV".into());
    }
    let transcription = checked_text(
        Command::new(binary("VOCOM_ASR_BIN", "vocom-asr")).args(&args[..2]),
        "ASR",
    )?;
    eprintln!("User: {transcription}");
    let response = checked_text(
        Command::new(binary("VOCOM_LLM_BIN", "fusion-llm")).arg(&transcription),
        "LLM",
    )?;
    eprintln!("Assistant: {response}");
    let mut tts = Command::new(binary("VOCOM_TTS_BIN", "vocom-tts"))
        .args(&args[2..])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()?;
    {
        let mut stdin = tts.stdin.take().ok_or("could not open TTS input")?;
        if let Err(e) = writeln!(stdin, "{response}") {
            let _ = tts.kill();
            let _ = tts.wait();
            return Err(e.into());
        }
    }
    let status = tts.wait()?;
    if !status.success() {
        return Err(format!("TTS failed: {status}").into());
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
