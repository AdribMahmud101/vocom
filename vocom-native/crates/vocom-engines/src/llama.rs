//! llama.cpp OpenAI-compatible chat-completions client.

use std::{
    io::{BufRead, BufReader},
    time::Duration,
};

use serde_json::{json, Value};
use ureq::AgentBuilder;
use vocom_core::{CancelToken, Llm, Result, Turn, VocomError};

pub const DEFAULT_SYSTEM_PROMPT: &str =
    "You are an English voice assistant. Reply briefly in spoken English.";

/// A streamed text delta. The first nonempty delta is reported separately so
/// hosts can measure first-token latency without buffering the full reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlmStreamEvent {
    FirstToken(String),
    Token(String),
}

impl LlmStreamEvent {
    pub fn as_str(&self) -> &str {
        match self {
            Self::FirstToken(text) | Self::Token(text) => text,
        }
    }
}

/// Ling-3.0-tiny served by llama.cpp. The frozen [`Llm`] trait returns a full
/// string; [`LlamaServer::generate_stream`] is the additive low-latency API.
pub struct LlamaServer {
    pub base_url: String,
    pub model_alias: String,
}

impl Default for LlamaServer {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:18081".into(),
            model_alias: "ling".into(),
        }
    }
}

impl LlamaServer {
    /// Generate with OpenAI `stream: true`, surfacing first-token and later
    /// chunks as they arrive. Returning `false` from `on_event`, or cancelling
    /// `cancel`, drops the response reader and closes the unfinished request.
    /// Cancellation is observed at SSE/NDJSON record boundaries.
    pub fn generate_stream<F>(
        &mut self,
        system: &str,
        history: &[Turn],
        cancel: &CancelToken,
        on_event: F,
    ) -> Result<String>
    where
        F: FnMut(LlmStreamEvent) -> bool,
    {
        check_cancelled(cancel)?;
        let body = build_request(&self.model_alias, system, history)?;
        let url = format!(
            "{}/v1/chat/completions",
            self.base_url.trim_end_matches('/')
        );
        let agent = AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(30))
            .timeout_write(Duration::from_secs(10))
            .build();
        let response = match agent
            .post(&url)
            .set("Content-Type", "application/json")
            .set("Accept", "text/event-stream")
            .send_string(&body)
        {
            Ok(response) => response,
            Err(ureq::Error::Status(status, response)) => {
                let detail = response.into_string().unwrap_or_default();
                return Err(VocomError::Engine(format!(
                    "llama.cpp returned HTTP {status}: {}",
                    detail.trim()
                )));
            }
            Err(error) => {
                return Err(VocomError::Engine(format!(
                    "llama.cpp request failed: {error}"
                )))
            }
        };
        check_cancelled(cancel)?;
        read_completion(BufReader::new(response.into_reader()), cancel, on_event)
    }
}

impl Llm for LlamaServer {
    fn generate(&mut self, system: &str, history: &[Turn], cancel: &CancelToken) -> Result<String> {
        let mut reply = String::new();
        self.generate_stream(system, history, cancel, |event| {
            reply.push_str(event.as_str());
            true
        })?;
        Ok(reply)
    }
}

fn build_request(model: &str, system: &str, history: &[Turn]) -> Result<String> {
    let mut messages = vec![json!({"role": "system", "content": system})];
    for turn in history {
        if !turn.user.is_empty() {
            messages.push(json!({"role": "user", "content": turn.user}));
        }
        if !turn.assistant.is_empty() {
            messages.push(json!({"role": "assistant", "content": turn.assistant}));
        }
    }
    let request = json!({
        "model": model,
        "messages": messages,
        "stream": true,
    });
    serde_json::to_string(&request)
        .map_err(|error| VocomError::Config(format!("could not encode LLM request: {error}")))
}

#[derive(Debug, PartialEq, Eq)]
enum ParsedChunk {
    Delta(String),
    Done,
}

/// Parse one SSE `data:` record or one raw NDJSON line. llama.cpp emits one
/// JSON object per record; role-only and usage-only records produce no delta.
fn parse_stream_line(line: &str) -> Result<Option<ParsedChunk>> {
    let line = line.trim();
    if line.is_empty() || line.starts_with(':') {
        return Ok(None);
    }
    let payload = if let Some(rest) = line.strip_prefix("data:") {
        rest.trim()
    } else if line.starts_with("event:") || line.starts_with("id:") || line.starts_with("retry:") {
        return Ok(None);
    } else {
        line
    };
    if payload.is_empty() {
        return Ok(None);
    }
    if payload == "[DONE]" {
        return Ok(Some(ParsedChunk::Done));
    }

    let value: Value = serde_json::from_str(payload)
        .map_err(|error| VocomError::Engine(format!("invalid LLM stream JSON: {error}")))?;
    if let Some(error) = value.get("error") {
        return Err(VocomError::Engine(format!(
            "llama.cpp stream error: {error}"
        )));
    }
    let choices = value
        .get("choices")
        .and_then(Value::as_array)
        .ok_or_else(|| VocomError::Engine("LLM stream payload has no choices".into()))?;
    let Some(choice) = choices.first() else {
        return Ok(None); // e.g. the final usage-only record
    };
    let delta = choice
        .get("delta")
        .and_then(|delta| delta.get("content"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if delta.is_empty() {
        Ok(None)
    } else {
        Ok(Some(ParsedChunk::Delta(delta.to_owned())))
    }
}

fn read_completion<R, F>(mut reader: R, cancel: &CancelToken, mut on_event: F) -> Result<String>
where
    R: BufRead,
    F: FnMut(LlmStreamEvent) -> bool,
{
    let mut reply = String::new();
    let mut line = String::new();
    loop {
        check_cancelled(cancel)?;
        line.clear();
        let read = reader.read_line(&mut line).map_err(|error| {
            if cancel.is_cancelled() {
                VocomError::Cancelled
            } else {
                VocomError::Engine(format!("could not read LLM stream: {error}"))
            }
        })?;
        if read == 0 {
            return Ok(reply); // also accepts close-delimited NDJSON
        }
        match parse_stream_line(&line)? {
            Some(ParsedChunk::Done) => {
                check_cancelled(cancel)?;
                return Ok(reply);
            }
            Some(ParsedChunk::Delta(delta)) => {
                check_cancelled(cancel)?;
                let event = if reply.is_empty() {
                    LlmStreamEvent::FirstToken(delta)
                } else {
                    LlmStreamEvent::Token(delta)
                };
                reply.push_str(event.as_str());
                if !on_event(event) {
                    return Err(VocomError::Cancelled);
                }
                check_cancelled(cancel)?;
            }
            None => {}
        }
    }
}

fn check_cancelled(cancel: &CancelToken) -> Result<()> {
    if cancel.is_cancelled() {
        Err(VocomError::Cancelled)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn request_json_has_the_openai_streaming_shape() {
        let history = vec![
            Turn {
                user: "Hello".into(),
                assistant: "Hi there".into(),
            },
            Turn {
                user: "How are you?".into(),
                assistant: String::new(),
            },
        ];
        let request: Value =
            serde_json::from_str(&build_request("ling", DEFAULT_SYSTEM_PROMPT, &history).unwrap())
                .unwrap();
        assert_eq!(request["model"], "ling");
        assert_eq!(request["stream"], true);
        assert_eq!(
            request["messages"],
            json!([
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
                {"role": "user", "content": "How are you?"},
            ])
        );
        assert_eq!(
            DEFAULT_SYSTEM_PROMPT,
            "You are an English voice assistant. Reply briefly in spoken English."
        );
    }

    #[test]
    fn stream_parser_accepts_canned_ndjson_lines() {
        let lines = [
            r#"{"choices":[{"delta":{"role":"assistant"}}]}"#,
            r#"{"choices":[{"delta":{"content":"Hello"}}]}"#,
            r#"{"choices":[{"delta":{"content":" world"}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            "[DONE]",
        ];
        let parsed: Vec<_> = lines
            .iter()
            .map(|line| parse_stream_line(line).unwrap())
            .collect();
        assert_eq!(
            parsed,
            vec![
                None,
                Some(ParsedChunk::Delta("Hello".into())),
                Some(ParsedChunk::Delta(" world".into())),
                None,
                Some(ParsedChunk::Done),
            ]
        );
    }

    #[test]
    fn sse_reader_surfaces_first_token_and_chunked_output() {
        let stream = concat!(
            ": keepalive\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
        );
        let mut events = Vec::new();
        let reply = read_completion(Cursor::new(stream), &CancelToken::new(), |event| {
            events.push(event);
            true
        })
        .unwrap();
        assert_eq!(reply, "Hello there");
        assert_eq!(
            events,
            vec![
                LlmStreamEvent::FirstToken("Hello".into()),
                LlmStreamEvent::Token(" there".into()),
            ]
        );
    }

    #[test]
    fn cancellation_drops_the_stream_and_a_pre_cancelled_call_does_no_io() {
        let cancel = CancelToken::new();
        let result = read_completion(
            Cursor::new("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n"),
            &cancel,
            |_| {
                cancel.cancel();
                true
            },
        );
        assert!(matches!(result, Err(VocomError::Cancelled)));

        let cancel = CancelToken::new();
        cancel.cancel();
        let mut server = LlamaServer {
            base_url: "not a URL".into(),
            model_alias: "ling".into(),
        };
        let result = server.generate_stream("system", &[], &cancel, |_| true);
        assert!(matches!(result, Err(VocomError::Cancelled)));
    }

    #[test]
    fn consumer_stop_and_stream_errors_are_surfaced() {
        let result = read_completion(
            Cursor::new("{\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n"),
            &CancelToken::new(),
            |_| false,
        );
        assert!(matches!(result, Err(VocomError::Cancelled)));

        let result = parse_stream_line(r#"{"error":{"message":"model unavailable"}}"#);
        assert!(
            matches!(result, Err(VocomError::Engine(message)) if message.contains("model unavailable"))
        );
    }
}
