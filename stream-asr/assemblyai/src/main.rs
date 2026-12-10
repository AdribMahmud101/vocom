use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use futures_util::{SinkExt, StreamExt};
use rustls::RootCertStore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, Mutex as AsyncMutex, Semaphore};
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::Connector;

const SOCKET_PATH: &str = "/data/local/tmp/stream-asr/assemblyai.sock";
const SECRET_DIR: &str = "/data/adb/vocom-secrets";
const MODEL_URL: &str = "wss://streaming.assemblyai.com/v3/ws?sample_rate=16000&encoding=pcm_s16le&mode=manual&speech_model=assemblyai-stt-3-7-realtime-agent";
const TICKET_TTL: Duration = Duration::from_secs(60);
const MAX_PCM: usize = 4 * 1024 * 1024 - 128;
const MAX_FRAME: usize = 8820;

#[derive(Serialize, Deserialize)]
struct Ticket {
    #[serde(rename = "Digest")]
    digest: [u8; 32],
    #[serde(rename = "Text")]
    text: String,
}

#[derive(Deserialize)]
struct TurnMsg {
    #[serde(rename = "type", default)]
    msg_type: String,
    #[serde(default)]
    turn_order: i32,
    #[serde(default)]
    transcript: String,
    #[serde(default)]
    end_of_turn: bool,
}

#[derive(Default)]
struct TurnTracker {
    turns: Mutex<BTreeMap<i32, String>>,
}

impl TurnTracker {
    fn new() -> Self {
        Self::default()
    }

    fn update(&self, turn_order: i32, transcript: &str) -> String {
        let clean = normalize_transcript(transcript);
        let mut turns = self.turns.lock().unwrap();
        if !clean.is_empty() {
            turns.insert(turn_order, clean);
        }
        Self::joined_locked(&turns)
    }

    fn text(&self) -> String {
        let turns = self.turns.lock().unwrap();
        Self::joined_locked(&turns)
    }

    fn joined_locked(turns: &BTreeMap<i32, String>) -> String {
        turns
            .values()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn normalize_transcript(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn ticket_dir() -> PathBuf {
    Path::new(SECRET_DIR).join("stream-tickets")
}

fn build_tls_connector() -> Result<Connector, String> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|e| format!("tls versions: {e}"))?
    .with_root_certificates(roots)
    .with_no_client_auth();
    Ok(Connector::Rustls(Arc::new(config)))
}

fn allowed(stream: &UnixStream) -> bool {
    let fd = stream.as_raw_fd();
    let mut cred = libc::ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    rc == 0 && (cred.uid == 0 || cred.uid == 2000)
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "consume" {
        if consume(Path::new(&args[2]), &ticket_dir()).is_err() {
            std::process::exit(1);
        }
        return;
    }
    if args.len() != 1 {
        eprintln!("usage: assemblyai-stream [consume WAV]");
        std::process::exit(1);
    }

    let key = match fs::read_to_string(Path::new(SECRET_DIR).join("assemblyai.key")) {
        Ok(k) if !k.trim().is_empty() => Arc::new(k.trim().to_string()),
        _ => {
            eprintln!("AssemblyAI key unavailable");
            std::process::exit(1);
        }
    };

    let tdir = ticket_dir();
    if let Err(e) = fs::create_dir_all(&tdir) {
        eprintln!("failed to create ticket dir: {e}");
        std::process::exit(1);
    }
    let _ = fs::set_permissions(&tdir, fs::Permissions::from_mode(0o700));

    if let Err(e) = fs::remove_file(SOCKET_PATH) {
        if e.kind() != std::io::ErrorKind::NotFound {
            eprintln!("failed to remove stale socket: {e}");
            std::process::exit(1);
        }
    }

    let listener = match UnixListener::bind(SOCKET_PATH) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("failed to bind {SOCKET_PATH}: {e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = fs::set_permissions(SOCKET_PATH, fs::Permissions::from_mode(0o666)) {
        eprintln!("failed to chmod {SOCKET_PATH}: {e}");
        std::process::exit(1);
    }

    let connector = match build_tls_connector() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("TLS init failed: {e}");
            std::process::exit(1);
        }
    };

    tokio::spawn(expire_tickets(tdir));
    eprintln!("AssemblyAI streaming ready");

    let sessions = Arc::new(Semaphore::new(4));
    loop {
        let (conn, _) = match listener.accept().await {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("accept failed: {e}");
                std::process::exit(1);
            }
        };
        if !allowed(&conn) {
            drop(conn);
            continue;
        }
        let permit = match sessions.clone().try_acquire_owned() {
            Ok(p) => p,
            Err(_) => {
                drop(conn);
                continue;
            }
        };
        let key = Arc::clone(&key);
        let connector = connector.clone();
        tokio::spawn(async move {
            let _permit = permit;
            match timeout(
                Duration::from_secs(135),
                stream_session(conn, &key, connector),
            )
            .await
            {
                Ok(Ok(())) => {}
                Ok(Err(e)) => eprintln!("ASR streaming failed: {e}"),
                Err(_) => eprintln!("ASR streaming failed: session deadline exceeded"),
            }
        });
    }
}

async fn send_line(writer: &AsyncMutex<tokio::net::unix::OwnedWriteHalf>, line: &str) -> Result<(), String> {
    let mut guard = writer.lock().await;
    let payload = format!("{line}\n");
    timeout(Duration::from_secs(1), guard.write_all(payload.as_bytes()))
        .await
        .map_err(|_| "unix write timeout".to_string())?
        .map_err(|e| format!("unix write: {e}"))?;
    Ok(())
}

async fn stream_session(conn: UnixStream, key: &str, connector: Connector) -> Result<(), String> {
    let mut req = MODEL_URL
        .into_client_request()
        .map_err(|e| format!("request build: {e}"))?;
    req.headers_mut().insert(
        "Authorization",
        HeaderValue::from_str(key).map_err(|e| format!("auth header: {e}"))?,
    );

    let (ws_stream, _resp) = timeout(
        Duration::from_secs(3),
        tokio_tungstenite::connect_async_tls_with_config(req, None, false, Some(connector)),
    )
    .await
    .map_err(|_| "provider handshake timeout".to_string())?
    .map_err(|e| format!("provider handshake: {e}"))?;

    let (mut ws_tx, mut ws_rx) = ws_stream.split();
    let (mut unix_rx, unix_tx) = conn.into_split();
    let unix_tx = Arc::new(AsyncMutex::new(unix_tx));

    send_line(&unix_tx, "R").await?;

    let tracker = Arc::new(TurnTracker::new());
    let (final_tx, mut final_rx) = mpsc::channel::<Result<(), String>>(16);

    let reader_tracker = Arc::clone(&tracker);
    let reader_unix_tx = Arc::clone(&unix_tx);
    let reader_task = tokio::spawn(async move {
        while let Some(item) = ws_rx.next().await {
            match item {
                Ok(Message::Text(txt)) => {
                    if let Ok(msg) = serde_json::from_str::<TurnMsg>(&txt) {
                        if msg.msg_type == "Turn" {
                            let combined = reader_tracker.update(msg.turn_order, &msg.transcript);
                            let ep = if msg.end_of_turn { 1 } else { 0 };
                            let _ = send_line(&reader_unix_tx, &format!("P {ep} {combined}")).await;
                            if msg.end_of_turn {
                                let _ = final_tx.try_send(Ok(()));
                            }
                        }
                    }
                }
                Ok(Message::Close(_)) => {
                    let _ = final_tx.try_send(Err("provider closed websocket".to_string()));
                    return;
                }
                Ok(_) => {}
                Err(e) => {
                    let _ = final_tx.try_send(Err(format!("provider read: {e}")));
                    return;
                }
            }
        }
        let _ = final_tx.try_send(Err("provider stream ended".to_string()));
    });

    let mut hasher = Sha256::new();
    let mut frame = [0u8; MAX_FRAME];
    let mut total: usize = 0;
    let mut session_err: Option<String> = None;

    loop {
        let mut sz_buf = [0u8; 4];
        match timeout(Duration::from_secs(4), unix_rx.read_exact(&mut sz_buf)).await {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                session_err = Some(format!("unix read size: {e}"));
                break;
            }
            Err(_) => {
                session_err = Some("unix read timeout".to_string());
                break;
            }
        }
        let size = u32::from_be_bytes(sz_buf) as usize;
        if size == 0 {
            break;
        }
        if size > MAX_FRAME || size % 2 != 0 || total + size > MAX_PCM {
            session_err = Some("invalid PCM frame".to_string());
            break;
        }
        match timeout(Duration::from_secs(4), unix_rx.read_exact(&mut frame[..size])).await {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                session_err = Some(format!("unix read frame: {e}"));
                break;
            }
            Err(_) => {
                session_err = Some("unix frame timeout".to_string());
                break;
            }
        }
        total += size;
        hasher.update(&frame[..size]);
        let mut audio = resample(&frame[..size]);
        boost_pcm_s16le(&mut audio);
        if audio.len() < 1600 {
            audio.resize(1600, 0);
        }
        match timeout(Duration::from_secs(1), ws_tx.send(Message::Binary(audio))).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                session_err = Some(format!("provider write: {e}"));
                break;
            }
            Err(_) => {
                session_err = Some("provider write timeout".to_string());
                break;
            }
        }
    }

    if let Some(err) = session_err {
        terminate_ws(&mut ws_tx).await;
        reader_task.abort();
        return Err(err);
    }
    if total == 0 {
        terminate_ws(&mut ws_tx).await;
        reader_task.abort();
        return Err("empty audio".to_string());
    }

    // Drain any end-of-turn notifications that arrived before ForceEndpoint.
    let mut reader_err: Option<String> = None;
    while let Ok(ev) = final_rx.try_recv() {
        if let Err(e) = ev {
            reader_err = Some(e);
            break;
        }
    }

    let started = Instant::now();
    if reader_err.is_none() {
        let send_res = timeout(
            Duration::from_secs(1),
            ws_tx.send(Message::Text(r#"{"type":"ForceEndpoint"}"#.to_string())),
        )
        .await;
        match send_res {
            Ok(Ok(())) => {
                if let Ok(Some(Err(e))) =
                    timeout(Duration::from_millis(1800), final_rx.recv()).await
                {
                    reader_err = Some(e);
                }
            }
            Ok(Err(e)) => reader_err = Some(format!("ForceEndpoint send: {e}")),
            Err(_) => reader_err = Some("ForceEndpoint timeout".to_string()),
        }
    }

    terminate_ws(&mut ws_tx).await;
    reader_task.abort();

    let transcript = tracker.text();
    if transcript.is_empty() {
        return Err(reader_err.unwrap_or_else(|| "provider final empty".to_string()));
    }
    if transcript.len() > 16384 {
        return Err("provider final oversized".to_string());
    }

    let digest: [u8; 32] = hasher.finalize().into();
    let id = save_ticket(
        &ticket_dir(),
        &Ticket {
            digest,
            text: transcript.clone(),
        },
    )?;
    send_line(&unix_tx, &format!("F {id} {transcript}")).await?;
    eprintln!(
        "ASR streaming final endpoint_ms={} audio_ms={} chars={}",
        started.elapsed().as_millis(),
        total * 1000 / 88200,
        transcript.len()
    );
    Ok(())
}

async fn terminate_ws<S>(ws_tx: &mut S)
where
    S: futures_util::Sink<Message> + Unpin,
{
    let _ = timeout(
        Duration::from_millis(300),
        ws_tx.send(Message::Text(r#"{"type":"Terminate"}"#.to_string())),
    )
    .await;
    let _ = timeout(Duration::from_millis(200), ws_tx.close()).await;
}

// Smooth soft-limiting gain boost for quiet VOICE_COMMUNICATION mic audio:
// lifts ~0.04 RMS speech by ~2.8x without hard-clipping loud speech.
fn boost_pcm_s16le(pcm: &mut [u8]) {
    for chunk in pcm.chunks_exact_mut(2) {
        let x = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0;
        let y = (3.0 * x) / (1.0 + 2.0 * x.abs());
        let sample = (y * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        chunk.copy_from_slice(&sample.to_le_bytes());
    }
}

// Average each output sample over its interval in the 44.1 kHz input.
fn resample(pcm: &[u8]) -> Vec<u8> {
    const INPUT_STEP: usize = 160;
    const OUTPUT_STEP: usize = 441;
    let out_samples = (pcm.len() / 2) * INPUT_STEP / OUTPUT_STEP;
    let mut out = vec![0u8; out_samples * 2];
    for i in 0..out_samples {
        let start = i * OUTPUT_STEP;
        let end = start + OUTPUT_STEP;
        let mut sum: i64 = 0;
        let mut pos = start;
        while pos < end {
            let index = pos / INPUT_STEP;
            let next = end.min((index + 1) * INPUT_STEP);
            let value = i16::from_le_bytes([pcm[2 * index], pcm[2 * index + 1]]) as i64;
            sum += value * (next - pos) as i64;
            pos = next;
        }
        let sample = (sum / OUTPUT_STEP as i64) as i16;
        let bytes = sample.to_le_bytes();
        out[2 * i] = bytes[0];
        out[2 * i + 1] = bytes[1];
    }
    out
}

fn save_ticket(dir: &Path, entry: &Ticket) -> Result<String, String> {
    let mut token = [0u8; 16];
    getrandom::getrandom(&mut token).map_err(|e| format!("rand: {e}"))?;
    let id = hex::encode(token);
    let data = serde_json::to_vec(entry).map_err(|e| format!("json: {e}"))?;
    let path = dir.join(&id);
    fs::write(&path, data).map_err(|e| format!("write ticket: {e}"))?;
    let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    Ok(id)
}

async fn expire_tickets(dir: PathBuf) {
    loop {
        if let Ok(entries) = fs::read_dir(&dir) {
            let now = SystemTime::now();
            for entry in entries.flatten() {
                if let Ok(meta) = entry.metadata() {
                    if let Ok(modified) = meta.modified() {
                        if now.duration_since(modified).unwrap_or_default() > TICKET_TTL {
                            let _ = fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
        tokio::time::sleep(TICKET_TTL).await;
    }
}

fn consume(wav_path: &Path, dir: &Path) -> Result<(), String> {
    let wav = fs::read(wav_path).map_err(|e| format!("read wav: {e}"))?;
    if wav.len() < 84
        || &wav[..4] != b"RIFF"
        || &wav[8..12] != b"WAVE"
        || &wav[36..40] != b"data"
        || &wav[wav.len() - 40..wav.len() - 32] != b"aaid\x20\x00\x00\x00"
    {
        return Err("no streaming ticket".to_string());
    }
    let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
    if data_len != wav.len() - 84 {
        return Err("no streaming ticket".to_string());
    }
    let id = std::str::from_utf8(&wav[wav.len() - 32..]).map_err(|_| "invalid ticket id")?;
    if hex::decode(id).is_err() {
        return Err("invalid ticket id".to_string());
    }
    let path = dir.join(id);
    let meta = fs::metadata(&path).map_err(|_| "streaming ticket expired or missing")?;
    let modified = meta.modified().map_err(|_| "ticket mtime")?;
    if SystemTime::now().duration_since(modified).unwrap_or_default() > TICKET_TTL {
        return Err("streaming ticket expired or missing".to_string());
    }
    let data = fs::read(&path).map_err(|e| format!("read ticket: {e}"))?;
    let entry: Ticket = serde_json::from_slice(&data).map_err(|e| format!("parse ticket: {e}"))?;
    let actual: [u8; 32] = Sha256::digest(&wav[44..wav.len() - 40]).into();
    if entry.digest != actual {
        return Err("streaming ticket audio mismatch".to_string());
    }
    fs::remove_file(&path).map_err(|e| format!("remove ticket: {e}"))?;
    eprintln!("ASR backend=assemblyai-streaming");
    println!("{}", entry.text);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_recorded_frames() {
        for size in [1764usize, 3528, 8820] {
            let sample: i16 = -1200;
            let mut input = vec![0u8; size];
            for chunk in input.chunks_exact_mut(2) {
                chunk.copy_from_slice(&sample.to_le_bytes());
            }
            let out = resample(&input);
            let want = size / 1764 * 640;
            assert_eq!(out.len(), want);
            for chunk in out.chunks_exact(2) {
                assert_eq!(i16::from_le_bytes([chunk[0], chunk[1]]), sample);
            }
        }
    }

    #[test]
    fn test_boost_pcm_soft_limits() {
        let quiet: i16 = 1310; // ~0.04 full-scale
        let loud: i16 = 29490; // ~0.90 full-scale
        let mut pcm = Vec::new();
        pcm.extend_from_slice(&quiet.to_le_bytes());
        pcm.extend_from_slice(&loud.to_le_bytes());
        boost_pcm_s16le(&mut pcm);
        let q_out = i16::from_le_bytes([pcm[0], pcm[1]]);
        let l_out = i16::from_le_bytes([pcm[2], pcm[3]]);
        assert!(q_out > 3200 && q_out < 3900, "quiet boosted to {q_out}");
        assert!(l_out > 30000 && l_out <= 32767, "loud soft-limited to {l_out}");
    }

    #[test]
    fn test_turn_tracker_preserves_partials_and_deduplicates() {
        let tr = TurnTracker::new();
        assert_eq!(tr.update(0, "Hello"), "Hello");
        assert_eq!(tr.update(0, "Hello there."), "Hello there.");
        assert_eq!(tr.update(0, "   "), "Hello there.");
        assert_eq!(tr.update(1, "How are\nyou?"), "Hello there. How are you?");
        assert_eq!(tr.text(), "Hello there. How are you?");
    }

    #[test]
    fn test_ticket_roundtrip_and_consume() {
        let dir = std::env::temp_dir().join("assemblyai-ticket-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let pcm = vec![0x11u8, 0x22, 0x33, 0x44];
        let digest: [u8; 32] = Sha256::digest(&pcm).into();
        let id = save_ticket(
            &dir,
            &Ticket {
                digest,
                text: "Yes.".to_string(),
            },
        )
        .unwrap();

        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((pcm.len() + 36 + 40) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&44100u32.to_le_bytes());
        wav.extend_from_slice(&88200u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);
        wav.extend_from_slice(b"aaid\x20\x00\x00\x00");
        wav.extend_from_slice(id.as_bytes());

        let wav_path = dir.join("test.wav");
        fs::write(&wav_path, &wav).unwrap();
        assert!(consume(&wav_path, &dir).is_ok());
        // One-use ticket must fail on second consume.
        assert!(consume(&wav_path, &dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
