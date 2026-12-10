//! Warm ASR daemon: loads the Parakeet/sherpa-onnx session ONCE, then serves
//! one transcript per Unix-socket connection.
//!
//! Usage: warm-asr-daemon SOCKET_PATH MODEL_DIR
//! Request line: WAV_PATH\n   Response line: TRANSCRIPT\n (or ERROR <msg>\n)
//! Keeps the CLI contract of vocom-asr MODEL_DIR WAV for the client shim.

use sherpa_onnx::{
    OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig, Wave,
};
use std::env;
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::time::Instant;

type BoxError = Box<dyn Error>;

fn recognizer_config(model_dir: &str) -> Result<OfflineRecognizerConfig, BoxError> {
    let path = |name: &str| -> Result<String, BoxError> {
        let p = Path::new(model_dir).join(name);
        if !p.is_file() {
            return Err(format!("missing model file: {}", p.display()).into());
        }
        Ok(p.to_string_lossy().into_owned())
    };
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.transducer = OfflineTransducerModelConfig {
        encoder: Some(path("encoder.int8.onnx")?),
        decoder: Some(path("decoder.int8.onnx")?),
        joiner: Some(path("joiner.int8.onnx")?),
    };
    config.model_config.tokens = Some(path("tokens.txt")?);
    config.model_config.model_type = Some("nemo_transducer".into());
    config.model_config.num_threads = 4;
    Ok(config)
}

fn handle(mut conn: UnixStream, recognizer: &OfflineRecognizer, seq: u64) -> Result<(), BoxError> {
    let mut reader = BufReader::new(conn.try_clone()?);
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(());
    }
    let wav_path = line.trim_end_matches(['\r', '\n']);
    let started = Instant::now();

    let wave = Wave::read(wav_path).ok_or("could not read mono WAV file")?;
    let load_done = started.elapsed();

    let stream = recognizer.create_stream();
    stream.accept_waveform(wave.sample_rate(), wave.samples());
    recognizer.decode(&stream);
    let result = stream.get_result().ok_or("could not read recognition result")?;
    let elapsed = started.elapsed();

    eprintln!(
        "[asr] seq={} wav={} wav_read={}ms decode_wall={}ms text={:?}",
        seq,
        wav_path,
        load_done.as_millis(),
        elapsed.as_millis(),
        result.text
    );

    writeln!(conn, "{}", result.text)?;
    conn.flush()?;
    Ok(())
}

fn main() {
    let mut args = env::args().skip(1);
    let socket_path = match args.next() {
        Some(v) => v,
        None => {
            eprintln!("usage: warm-asr-daemon SOCKET_PATH MODEL_DIR");
            std::process::exit(2);
        }
    };
    let model_dir = match args.next() {
        Some(v) => v,
        None => {
            eprintln!("usage: warm-asr-daemon SOCKET_PATH MODEL_DIR");
            std::process::exit(2);
        }
    };

    eprintln!("[asr] initializing recognizer once from {}", model_dir);
    let init_started = Instant::now();
    let config = match recognizer_config(&model_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[asr] config error: {e}");
            std::process::exit(1);
        }
    };
    let recognizer = match OfflineRecognizer::create(&config) {
        Some(r) => r,
        None => {
            eprintln!("[asr] could not initialize Parakeet recognizer");
            std::process::exit(1);
        }
    };
    eprintln!(
        "[asr] model resident in {} ms; listening on {}",
        init_started.elapsed().as_millis(),
        socket_path
    );

    let _ = std::fs::remove_file(&socket_path);
    let listener = match UnixListener::bind(&socket_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[asr] bind failed: {e}");
            std::process::exit(1);
        }
    };

    // Callers run as the shell user while the daemon runs as root.
    if let Err(e) = std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o777)) {
        eprintln!("[asr] chmod socket failed: {e}");
    }

    let mut seq = 0u64;
    for conn in listener.incoming() {
        match conn {
            Ok(conn) => {
                seq += 1;
                if let Err(e) = handle(conn, &recognizer, seq) {
                    eprintln!("[asr] request {seq} error: {e}");
                }
            }
            Err(e) => eprintln!("[asr] accept error: {e}"),
        }
    }
}
