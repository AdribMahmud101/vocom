use serde_json::json;
use std::{env, fs, process::ExitCode, time::Duration};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let prompt = env::args().nth(1).ok_or("usage: vocom-llm PROMPT")?;
    if prompt.trim().is_empty() {
        return Err("prompt must not be empty".into());
    }
    let base = env::var("VOCOM_LLM_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(120))
        .build()?;
    let history_path = env::var_os("VOCOM_HISTORY_FILE");
    let mut history: Vec<serde_json::Value> = match &history_path {
        Some(path) if std::path::Path::new(path).exists() => {
            serde_json::from_slice(&fs::read(path)?)?
        }
        _ => Vec::new(),
    };
    // Keep recent turns bounded so the prompt does not grow without limit.
    if history.len() > 12 {
        history.drain(..history.len() - 12);
    }
    let mut messages = vec![
        json!({"role": "system", "content": "You are a voice assistant. Reply briefly in natural spoken language."}),
    ];
    messages.extend(history.iter().cloned());
    messages.push(json!({"role": "user", "content": prompt}));
    let result: serde_json::Value = client
        .post(format!(
            "{}/v1/chat/completions",
            base.trim_end_matches('/')
        ))
        .json(&json!({
            "messages": messages,
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": false,
            "max_tokens": 32
        }))
        .send()?
        .error_for_status()?
        .json()?;
    let raw = result["choices"][0]["message"]["content"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("LLM response contained no text")?;
    // Stop at the first sentence end so generation ends at the words actually spoken.
    let text = if let Some(i) = raw.find(|c| c == '.' || c == '!' || c == '?') {
        raw[..=i].trim()
    } else {
        raw.trim()
    };
    if let Some(path) = history_path {
        history.push(json!({"role": "user", "content": prompt}));
        history.push(json!({"role": "assistant", "content": text}));
        let path = std::path::PathBuf::from(path);
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, serde_json::to_vec(&history)?)?;
        fs::rename(tmp, path)?;
    }
    println!("{text}");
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
