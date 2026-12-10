use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::{header, HeaderMap, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Router,
};
use std::{
    env,
    net::{Ipv4Addr, SocketAddrV4},
    sync::Arc,
    time::Duration,
};
use tokio::{process::Command, sync::Semaphore};

const PAGE: &str = include_str!("audio.html");

#[derive(Clone)]
struct AppState {
    origin: String,
    turn: Arc<Semaphore>,
}

async fn voice_turn(State(state): State<AppState>, headers: HeaderMap, data: Bytes) -> Response {
    if headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) != Some(&state.origin) {
        return (StatusCode::FORBIDDEN, "invalid origin").into_response();
    }
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return (StatusCode::BAD_REQUEST, "expected a WAV file").into_response();
    }
    let _permit = match state.turn.try_acquire() {
        Ok(p) => p,
        Err(_) => return (StatusCode::CONFLICT, "another turn is running").into_response(),
    };
    match run_turn(data).await {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, "audio/wav"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            bytes,
        )
            .into_response(),
        Err(e) => {
            eprintln!("turn failed: {e}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "voice turn failed; check server logs",
            )
                .into_response()
        }
    }
}

async fn run_turn(data: Bytes) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    let asr_model = env::var("VOCOM_ASR_MODEL")?;
    let tts_model = env::var("VOCOM_TTS_MODEL")?;
    let runner = env::var("VOCOM_TURN_BIN").unwrap_or_else(|_| "vocom-turn".into());
    let voice = env::var("VOCOM_VOICE").unwrap_or_else(|_| "F1".into());
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.wav");
    let output = dir.path().join("output.wav");
    std::fs::write(&input, &data)?;
    let mut command = Command::new(runner);
    command
        .arg(asr_model)
        .arg(&input)
        .arg(tts_model)
        .arg(voice)
        .arg(&output);
    command.kill_on_drop(true);
    let child = command.spawn()?;
    let status = tokio::time::timeout(Duration::from_secs(180), child.wait_with_output()).await??;
    if !status.status.success() {
        return Err(format!(
            "turn runner exited {}: {}",
            status.status,
            String::from_utf8_lossy(&status.stderr)
        )
        .into());
    }
    let bytes = std::fs::read(output)?;
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("invalid TTS WAV".into());
    }
    Ok(bytes)
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let mut args = env::args().skip(1);
    let port = match args.next().as_deref() {
        None => 18765,
        Some("--port") => args
            .next()
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|v| *v != 0)
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "expected --port 1..65535")
            })?,
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "usage: vocom-edge [--port PORT]",
            ))
        }
    };
    let state = AppState {
        origin: format!("http://127.0.0.1:{port}"),
        turn: Arc::new(Semaphore::new(1)),
    };
    let app = Router::new()
        .route("/", get(|| async { Html(PAGE) }))
        .route("/health", get(|| async { "ok\n" }))
        .route("/turn", post(voice_turn))
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
        .with_state(state);
    let listener =
        tokio::net::TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).await?;
    eprintln!("Vocom Edge: http://127.0.0.1:{port}/");
    axum::serve(listener, app).await
}
