use serde_json::{json, Value};
use std::{env, fs, process::ExitCode, time::Duration};

const MAX_TOOL_ROUNDS: usize = 2;

/// Strict, compact tool schemas compiled by `llama-server --jinja` into GBNF grammars.
/// Keep active tools small (<= 8) and use enums/ranges so the sampler enforces valid syntax.
fn active_tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "set_light",
                "description": "Turn a room light on or off.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "room": {
                            "type": "string",
                            "enum": ["bedroom", "kitchen", "living_room", "office"]
                        },
                        "action": {
                            "type": "string",
                            "enum": ["on", "off"]
                        }
                    },
                    "required": ["room", "action"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "set_alarm",
                "description": "Set an alarm for a 24-hour time.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hour": { "type": "integer", "minimum": 0, "maximum": 23 },
                        "minute": { "type": "integer", "minimum": 0, "maximum": 59 },
                        "label": { "type": "string" }
                    },
                    "required": ["hour", "minute"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get the current local time.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }
        }
    ])
}

/// Semantic validation + execution layer.
/// GBNF guarantees valid JSON/types/enums; Rust validates semantic logic and returns
/// structured errors so the model can self-correct on retry.
fn execute_tool(name: &str, args: &Value) -> Result<String, String> {
    match name {
        "set_light" => {
            let room = args["room"]
                .as_str()
                .ok_or_else(|| "missing string field 'room'".to_string())?;
            let action = args["action"]
                .as_str()
                .ok_or_else(|| "missing string field 'action'".to_string())?;
            if !matches!(room, "bedroom" | "kitchen" | "living_room" | "office") {
                return Err(format!("unknown room '{room}'"));
            }
            if !matches!(action, "on" | "off") {
                return Err(format!("invalid action '{action}'"));
            }
            eprintln!("TOOL_EXEC set_light room={room} action={action}");
            Ok(json!({"ok": true, "room": room, "action": action}).to_string())
        }
        "set_alarm" => {
            let hour = args["hour"]
                .as_i64()
                .ok_or_else(|| "missing integer 'hour'".to_string())?;
            let minute = args["minute"]
                .as_i64()
                .ok_or_else(|| "missing integer 'minute'".to_string())?;
            if !(0..=23).contains(&hour) || !(0..=59).contains(&minute) {
                return Err(format!("invalid 24h time {hour:02}:{minute:02}; hour must be 0-23, minute 0-59"));
            }
            let label = args["label"].as_str().unwrap_or("alarm").trim();
            eprintln!("TOOL_EXEC set_alarm time={hour:02}:{minute:02} label={label}");
            Ok(json!({
                "ok": true,
                "time": format!("{hour:02}:{minute:02}"),
                "label": label
            })
            .to_string())
        }
        "get_time" => {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            eprintln!("TOOL_EXEC get_time epoch={now}");
            Ok(json!({"ok": true, "unix_epoch": now}).to_string())
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

fn first_sentence(raw: &str) -> String {
    if let Some(i) = raw.find(|c| c == '.' || c == '!' || c == '?') {
        raw[..=i].trim().to_string()
    } else {
        raw.trim().to_string()
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let prompt = env::args().nth(1).ok_or("usage: fusion-llm PROMPT")?;
    if prompt.trim().is_empty() {
        return Err("prompt must not be empty".into());
    }
    let base = env::var("VOCOM_LLM_URL").unwrap_or_else(|_| "http://127.0.0.1:18081".into());
    let enable_tools = env::var("VOCOM_ENABLE_TOOLS")
        .map(|v| v != "0" && v.to_lowercase() != "false")
        .unwrap_or(true);

    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(120))
        .build()?;

    let history_path = env::var_os("VOCOM_HISTORY_FILE");
    let mut history: Vec<Value> = match &history_path {
        Some(path) if std::path::Path::new(path).exists() => {
            serde_json::from_slice(&fs::read(path)?)?
        }
        _ => Vec::new(),
    };
    if history.len() > 12 {
        history.drain(..history.len() - 12);
    }

    let mut messages: Vec<Value> = Vec::new();
    messages.extend(history.iter().cloned());
    messages.push(json!({"role": "user", "content": prompt}));

    let endpoint = format!("{}/v1/chat/completions", base.trim_end_matches('/'));
    let tools = active_tools();
    let mut final_text: Option<String> = None;
    let mut allow_tools = enable_tools;

    for round in 0..=MAX_TOOL_ROUNDS {
        let mut body = json!({
            "messages": messages,
            "temperature": 0.0,
            "stream": false,
            "max_tokens": 96
        });
        if allow_tools && round < MAX_TOOL_ROUNDS {
            body["tools"] = tools.clone();
            body["tool_choice"] = json!("auto");
        }

        let result: Value = client
            .post(&endpoint)
            .json(&body)
            .send()?
            .error_for_status()?
            .json()?;
        let msg = &result["choices"][0]["message"];

        if let Some(calls) = msg["tool_calls"].as_array().filter(|c| !c.is_empty()) {
            messages.push(msg.clone());
            let mut any_error = false;
            for call in calls {
                let id = call["id"].as_str().unwrap_or("call_0");
                let name = call["function"]["name"].as_str().unwrap_or("");
                let raw_args = call["function"]["arguments"].as_str().unwrap_or("{}");
                let parsed: Result<Value, String> = serde_json::from_str(raw_args)
                    .map_err(|e| format!("invalid JSON arguments: {e}"));
                let tool_output = match parsed.and_then(|v| execute_tool(name, &v)) {
                    Ok(ok) => ok,
                    Err(err) => {
                        any_error = true;
                        json!({"ok": false, "error": err}).to_string()
                    }
                };
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "name": name,
                    "content": tool_output
                }));
            }
            // Only keep tools enabled on the next round if a semantic error needs retry.
            allow_tools = any_error;
            continue;
        }

        if let Some(raw) = msg["content"].as_str().filter(|s| !s.trim().is_empty()) {
            final_text = Some(first_sentence(raw));
            break;
        }
    }

    let text = final_text.ok_or("LLM response contained no text")?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semantic_validation_rejects_invalid_alarm() {
        let err = execute_tool("set_alarm", &json!({"hour": 25, "minute": 99})).unwrap_err();
        assert!(err.contains("invalid 24h time"));
        let ok = execute_tool("set_alarm", &json!({"hour": 7, "minute": 30, "label": "gym"})).unwrap();
        assert!(ok.contains("07:30"));
    }

    #[test]
    fn test_set_light_valid_and_invalid() {
        let ok = execute_tool("set_light", &json!({"room": "bedroom", "action": "off"})).unwrap();
        assert!(ok.contains("\"ok\":true"));
        assert!(execute_tool("set_light", &json!({"room": "garage", "action": "off"})).is_err());
    }

    #[test]
    fn test_tool_schema_strictness() {
        let tools = active_tools();
        let arr = tools.as_array().unwrap();
        assert_eq!(arr.len(), 3);
        for t in arr {
            assert_eq!(t["function"]["parameters"]["additionalProperties"], json!(false));
        }
    }
}
