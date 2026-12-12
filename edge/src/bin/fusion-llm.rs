use serde_json::{json, Value};
use std::{env, fs, process::ExitCode, time::Duration};

const MAX_TOOL_ROUNDS: usize = 3;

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
        },
        {
            "type": "function",
            "function": {
                "name": "memory_recall",
                "description": "Search FlashMem long-term memory using natural language (hybrid dense + ColBERT MaxSim + 1-hop graph spreading).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language question or keywords to recall from memory."
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "memory_schema",
                "description": "Inspect exact FlashMem RushDB node labels, property names, and valid values before running memory_query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "label": {
                            "type": "string",
                            "enum": ["MEMORY_FACT", "ENTITY", "EPISODE", "SKILL"]
                        }
                    },
                    "required": ["label"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "memory_query",
                "description": "Execute a read-only structured filter query on a specific RushDB label (usually MEMORY_FACT or ENTITY). Use exact field names from memory_schema.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "label": {
                            "type": "string",
                            "enum": ["MEMORY_FACT", "ENTITY", "EPISODE", "SKILL"],
                            "description": "Node label to query (e.g. MEMORY_FACT for facts, ENTITY for people/devices/projects)."
                        },
                        "where_json": {
                            "type": "string",
                            "description": "JSON object filter, e.g. {\"status\":\"active\"} or {\"predicate\":\"USES_QUANT\"}."
                        },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 20 }
                    },
                    "required": ["label", "where_json"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "memory_forget",
                "description": "Mark a specific MEMORY_FACT as forgotten when explicitly corrected or deleted.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": { "type": "string" },
                        "reason": { "type": "string" }
                    },
                    "required": ["fact_id"],
                    "additionalProperties": false
                }
            }
        }
    ])
}

fn call_flashmem_tool(path: &str, payload: &Value) -> Result<String, String> {
    let base = env::var("FLASH_MEM_URL").unwrap_or_else(|_| "http://127.0.0.1:8090".into());
    let url = format!("{}{}", base.trim_end_matches('/'), path);
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(10))
        .build()
        .map_err(|e| format!("flashmem http client error: {e}"))?;
    let resp = client
        .post(&url)
        .json(payload)
        .send()
        .map_err(|e| format!("flashmem request to {url} failed: {e}"))?;
    let status = resp.status();
    let text = resp.text().unwrap_or_default();
    if !status.is_success() {
        return Err(format!("flashmem {path} returned HTTP {status}: {text}"));
    }
    Ok(text)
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
        "memory_recall" => {
            let query = args["query"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "missing non-empty string field 'query'".to_string())?;
            eprintln!("TOOL_EXEC memory_recall query={query}");
            call_flashmem_tool("/v1/recall/deep", &json!({ "query": query }))
        }
        "memory_schema" => {
            let label = args["label"]
                .as_str()
                .ok_or_else(|| "missing string field 'label'".to_string())?;
            if !matches!(label, "ENTITY" | "MEMORY_FACT" | "EPISODE" | "SKILL") {
                return Err(format!("unsupported label '{label}'"));
            }
            eprintln!("TOOL_EXEC memory_schema label={label}");
            call_flashmem_tool("/v1/tools/schema", &json!({ "label": label }))
        }
        "memory_query" => {
            let label = args["label"]
                .as_str()
                .ok_or_else(|| "missing string field 'label'".to_string())?;
            if !matches!(label, "ENTITY" | "MEMORY_FACT" | "EPISODE" | "SKILL") {
                return Err(format!("unsupported label '{label}'"));
            }
            let where_json = args["where_json"]
                .as_str()
                .ok_or_else(|| "missing string field 'where_json'".to_string())?;
            let limit = args["limit"].as_u64().unwrap_or(10).clamp(1, 20);
            // Semantic check: ensure where_json is valid JSON before calling FlashMem
            let _: Value = serde_json::from_str(where_json)
                .map_err(|e| format!("invalid where_json: {e}"))?;
            eprintln!("TOOL_EXEC memory_query label={label} limit={limit}");
            call_flashmem_tool(
                "/v1/tools/query",
                &json!({ "label": label, "where_json": where_json, "limit": limit }),
            )
        }
        "memory_forget" => {
            let fact_id = args["fact_id"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "missing non-empty string field 'fact_id'".to_string())?;
            let reason = args["reason"].as_str();
            eprintln!("TOOL_EXEC memory_forget fact_id={fact_id}");
            call_flashmem_tool(
                "/v1/tools/forget",
                &json!({ "fact_id": fact_id, "reason": reason }),
            )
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
        } else if round > 0 {
            // Final synthesis round: ensure model answers in plain text rather than emitting raw <tool_call> XML.
            let mut final_msgs = messages.clone();
            final_msgs.push(json!({
                "role": "user",
                "content": "Using the tool results above, give the final concise answer in plain text without calling any more tools."
            }));
            body["messages"] = Value::Array(final_msgs);
            body["max_tokens"] = json!(160);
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
            // Keep tools enabled if a semantic error needs retry OR if schema was just inspected
            // (so the model can chain memory_schema -> memory_query in one turn).
            let inspected_schema = calls
                .iter()
                .any(|c| c["function"]["name"].as_str() == Some("memory_schema"));
            allow_tools = any_error || inspected_schema;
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
        assert_eq!(arr.len(), 7);
        for t in arr {
            assert_eq!(t["function"]["parameters"]["additionalProperties"], json!(false));
        }
    }

    #[test]
    fn test_memory_tool_semantic_validation() {
        assert!(execute_tool("memory_recall", &json!({"query": ""})).is_err());
        assert!(execute_tool("memory_schema", &json!({"label": "INVALID"})).is_err());
        assert!(execute_tool("memory_query", &json!({"label": "MEMORY_FACT", "where_json": "{bad"})).is_err());
        assert!(execute_tool("memory_forget", &json!({"fact_id": ""})).is_err());
    }
}
