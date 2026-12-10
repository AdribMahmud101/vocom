//! stream-asr-daemon — resident streaming recognizer for the voice loop (L1).
//!
//! Loads the streaming GigaAM v4 model ONCE (exported into sherpa's online
//! NeMo contract, see asr-bench/GIGA_STREAMING_EXPORT_REPORT.md) and serves
//! live partials + endpoint flags over a Unix socket so the Kotlin loop can
//! make text-aware turn-end decisions instead of a blind 500 ms timer.
//!
//! Socket protocol (persistent connection, one command per line, responses
//! one line each):
//!
//!   Client -> daemon
//!     RESET\n                                  start a new utterance (fresh stream)
//!     AUDIO <n>\n  <n raw PCM16LE bytes>       44.1 kHz mono feed chunk
//!     FINISH\n                                 InputFinished + drain -> final text
//!     PING\n
//!
//!   Daemon -> client
//!     R\n                                     RESET ack
//!     P ep=<0|1> dms=<float> partial=<text>   after each AUDIO chunk
//!     F dms=<float> ep=<0|1> final=<text>     after FINISH
//!     OK\n                                    PING ack
//!     ERR <msg>\n                             any protocol error
//!
//! 44.1 kHz -> 16 kHz resampling: the daemon hands the 44.1 kHz samples to
//! the recognizer, whose feature extractor resamples in-stack (the same
//! path the offline warm daemon and the stream-harness use) — the loop's
//! 44.1 kHz capture contract and VAD constants are therefore untouched.
//!
//! Usage: stream-asr-daemon SOCKET_PATH MODEL_DIR
//!        [--rule1 <f>] [--rule2 <f>] [--rule3 <f>] [--threads <n>]

use sherpa_onnx::{
    OnlineModelConfig, OnlineRecognizer, OnlineRecognizerConfig, OnlineTransducerModelConfig,
    OnlineStream,
};
use std::env;
use std::error::Error;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

type BoxError = Box<dyn Error>;

const SAMPLE_RATE: i32 = 44100;
const MAX_AUDIO_BYTES: usize = 4 * 1024 * 1024;

fn model_file(dir: &str, name: &str) -> Result<String, BoxError> {
    let p = Path::new(dir).join(name);
    if !p.is_file() {
        return Err(format!("missing model file: {}", p.display()).into());
    }
    Ok(p.to_string_lossy().into_owned())
}

fn sanitize(text: &str) -> String {
    // Keep responses single-line: partial/final text is everything after the
    // key= prefix, so tabs/newlines inside ASR text must not survive.
    text.chars()
        .map(|c| if c == '\n' || c == '\t' || c == '\r' || c == '\0' { ' ' } else { c })
        .collect()
}

fn resp_partial(ep: bool, dms: f64, partial: &str) -> String {
    format!(
        "P ep={} dms={:.1} partial={}",
        if ep { 1 } else { 0 },
        dms,
        sanitize(partial)
    )
}

fn resp_final(dms: f64, ep: bool, text: &str) -> String {
    format!(
        "F dms={:.1} ep={} final={}",
        dms,
        if ep { 1 } else { 0 },
        sanitize(text)
    )
}

struct Daemon {
    rec: OnlineRecognizer,
    // Guards every recognizer call: sherpa's C API is thread-safe per object,
    // but decode/endpoints of distinct streams on ONE recognizer must not run
    // concurrently. Locks are held only during command processing, never
    // while waiting for client input, so an idle connection cannot wedge the
    // daemon for the next one.
    lock: Mutex<()>,
}

impl Daemon {
    fn decode_drain(&self, stream: &OnlineStream) {
        while self.rec.is_ready(stream) {
            self.rec.decode(stream);
        }
    }

    fn result_text(&self, stream: &OnlineStream) -> String {
        self.rec
            .get_result(stream)
            .map(|r| r.text)
            .unwrap_or_default()
    }

    fn endpoint(&self, stream: &OnlineStream) -> bool {
        self.rec.is_endpoint(stream)
    }
}

fn handle_conn(mut conn: UnixStream, daemon: Arc<Daemon>, conn_id: u64) {
    let mut reader = BufReader::new(match conn.try_clone() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[stream] conn#{conn_id} clone error: {e}");
            return;
        }
    });
    let mut stream: Option<OnlineStream> = None;
    let mut line = String::new();

    loop {
        line.clear();
        let n = match reader.read_line(&mut line) {
            Ok(0) => {
                eprintln!("[stream] conn#{conn_id} closed");
                break;
            }
            Ok(n) => n,
            Err(e) => {
                eprintln!("[stream] conn#{conn_id} read error: {e}");
                break;
            }
        };
        let _ = n;
        let cmdline = line.trim_end_matches(['\r', '\n']);
        let mut iter = cmdline.split(' ');
        let cmd = iter.next().unwrap_or("");

        let resp: Result<String, String> = match cmd {
            "RESET" => {
                let s = daemon.rec.create_stream();
                stream = Some(s);
                Ok("R".to_string())
            }
            "AUDIO" => match iter.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(nbytes) if nbytes > 0 && nbytes <= MAX_AUDIO_BYTES => {
                    let mut raw = vec![0u8; nbytes];
                    match reader.read_exact(&mut raw) {
                        Ok(()) => {
                            if stream.is_none() {
                                stream = Some(daemon.rec.create_stream());
                            }
                            let s = stream.as_ref().unwrap();
                            let samples: Vec<f32> = raw
                                .chunks_exact(2)
                                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                                .collect();
                            let t0 = Instant::now();
                            let _guard = daemon.lock.lock().unwrap();
                            s.accept_waveform(SAMPLE_RATE, &samples);
                            daemon.decode_drain(s);
                            let partial = daemon.result_text(s);
                            let ep = daemon.endpoint(s);
                            let dms = t0.elapsed().as_secs_f64() * 1000.0;
                            eprintln!(
                                "[stream] conn#{conn_id} AUDIO bytes={nbytes} dms={dms:.1} ep={} plen={}",
                                if ep { 1 } else { 0 },
                                partial.chars().count()
                            );
                            Ok(resp_partial(ep, dms, &partial))
                        }
                        Err(e) => Err(format!("audio read error: {e}")),
                    }
                }
                _ => Err("bad AUDIO byte count".to_string()),
            },
            "FINISH" => match stream.as_ref() {
                Some(s) => {
                    let t0 = Instant::now();
                    let _guard = daemon.lock.lock().unwrap();
                    s.input_finished();
                    daemon.decode_drain(s);
                    let text = daemon.result_text(s);
                    let ep = daemon.endpoint(s);
                    let dms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[stream] conn#{conn_id} FINISH dms={dms:.1} ep={} flen={}",
                        if ep { 1 } else { 0 },
                        text.chars().count()
                    );
                    Ok(resp_final(dms, ep, &text))
                }
                None => Err("no stream; send RESET first".to_string()),
            },
            "PING" => Ok("OK".to_string()),
            "" => continue, // tolerate blank lines
            other => Err(format!("unknown command: {other}")),
        };

        let out = match resp {
            Ok(r) => r,
            Err(msg) => format!("ERR {msg}"),
        };
        if let Err(e) = conn.write_all(out.as_bytes()).and_then(|_| conn.write_all(b"\n")) {
            eprintln!("[stream] conn#{conn_id} write error: {e}");
            break;
        }
        if let Err(e) = conn.flush() {
            eprintln!("[stream] conn#{conn_id} flush error: {e}");
            break;
        }
    }
}

struct Cli {
    socket: String,
    model_dir: String,
    rule1: f32,
    rule2: f32,
    rule3: f32,
    threads: i32,
}

fn parse_args() -> Result<Cli, String> {
    let mut it = env::args().skip(1);
    let socket = it.next().ok_or("usage: stream-asr-daemon SOCKET_PATH MODEL_DIR [--rule1 f] [--rule2 f] [--rule3 f] [--threads n]")?;
    let model_dir = it.next().ok_or("usage: stream-asr-daemon SOCKET_PATH MODEL_DIR")?;
    let mut rule1: Option<f32> = None;
    let mut rule2: Option<f32> = None;
    let mut rule3: Option<f32> = None;
    let mut threads = 4i32;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--rule1" => rule1 = Some(it.next().ok_or("--rule1 needs a value")?.parse().map_err(|_| "--rule1 must be a float")?),
            "--rule2" => rule2 = Some(it.next().ok_or("--rule2 needs a value")?.parse().map_err(|_| "--rule2 must be a float")?),
            "--rule3" => rule3 = Some(it.next().ok_or("--rule3 needs a value")?.parse().map_err(|_| "--rule3 must be a float")?),
            "--threads" => threads = it.next().ok_or("--threads needs a value")?.parse().map_err(|_| "--threads must be an int")?,
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    // Daemon-side endpoint contract for L1 (tuned empirically on-device):
    //  rule1 = pure trailing-silence rule (fires even with NO speech, e.g.
    //    on ambient noise) -> disabled (999 s) so IsEndpoint always requires
    //    speech; the Kotlin loop only consults it while capturing anyway.
    //  rule2 = speech-required trailing-silence rule = 2.0 s -> above the
    //    600-900 ms hesitation band and above the 1.3 s mid-file gaps in
    //    turn.wav, so a mid-utterance pause never produces an endpoint; a
    //    genuine end fires ~2 s later (Kotlin's 1200 ms hard fallback fires
    //    first; the punct gate is the early text-aware path).
    //  rule3 = utterance-length rule = 20 s (safety only; Kotlin caps at 15 s).
    Ok(Cli {
        socket,
        model_dir,
        rule1: rule1.unwrap_or(999.0),
        rule2: rule2.unwrap_or(2.0),
        rule3: rule3.unwrap_or(20.0),
        threads,
    })
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };

    eprintln!("[stream] initializing recognizer once from {}", cli.model_dir);
    let init_started = Instant::now();
    let encoder = model_file(&cli.model_dir, "encoder.int8.onnx").unwrap_or_else(|e| {
        eprintln!("[stream] {e}");
        std::process::exit(1);
    });
    let decoder = model_file(&cli.model_dir, "decoder.int8.onnx").unwrap_or_else(|e| {
        eprintln!("[stream] {e}");
        std::process::exit(1);
    });
    let joiner = model_file(&cli.model_dir, "joiner.int8.onnx").unwrap_or_else(|e| {
        eprintln!("[stream] {e}");
        std::process::exit(1);
    });
    let tokens = model_file(&cli.model_dir, "tokens.txt").unwrap_or_else(|e| {
        eprintln!("[stream] {e}");
        std::process::exit(1);
    });

    let mut config = OnlineRecognizerConfig::default();
    config.model_config = OnlineModelConfig {
        transducer: OnlineTransducerModelConfig {
            encoder: Some(encoder),
            decoder: Some(decoder),
            joiner: Some(joiner),
        },
        tokens: Some(tokens),
        model_type: Some("nemo_transducer".into()),
        num_threads: cli.threads,
        debug: false,
        ..Default::default()
    };
    config.decoding_method = Some("greedy_search".into());
    config.enable_endpoint = true;
    config.rule1_min_trailing_silence = cli.rule1;
    config.rule2_min_trailing_silence = cli.rule2;
    config.rule3_min_utterance_length = cli.rule3;

    println!("[step] create_online_recognizer");
    let recognizer = match OnlineRecognizer::create(&config) {
        Some(r) => r,
        None => {
            eprintln!("[stream] SherpaOnnxCreateOnlineRecognizer returned NULL");
            std::process::exit(1);
        }
    };
    eprintln!(
        "[stream] model resident in {} ms; endpoint rules r1={}s r2={}s r3={}s; listening on {}",
        init_started.elapsed().as_millis(),
        cli.rule1, cli.rule2, cli.rule3, cli.socket
    );

    let _ = std::fs::remove_file(&cli.socket);
    let listener = match UnixListener::bind(&cli.socket) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[stream] bind failed: {e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = std::fs::set_permissions(&cli.socket, std::fs::Permissions::from_mode(0o777)) {
        eprintln!("[stream] chmod socket failed: {e}");
    }

    let daemon = Arc::new(Daemon {
        rec: recognizer,
        lock: Mutex::new(()),
    });
    let mut conn_id = 0u64;
    for conn in listener.incoming() {
        match conn {
            Ok(conn) => {
                conn_id += 1;
                let d = daemon.clone();
                let id = conn_id;
                std::thread::spawn(move || handle_conn(conn, d, id));
            }
            Err(e) => eprintln!("[stream] accept error: {e}"),
        }
    }
}
