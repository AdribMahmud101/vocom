//! paradee-tts-daemon: resident TTS daemon.
//!
//! Loads the Paradee synthesis ONNX once, plus the Paradee G2P model
//! (g2p.onnx + g2p.json.gz), and serves one request per connection:
//!
//!   Request:  `VOICE\tSPEED\tOUTPUT\tTEXT_LEN\n` + TEXT_LEN bytes of text
//!   Response: `OK <g2p_ms> <synth_ms> <wall_ms>\n` or `ERR <msg>\n`
//!
//! G2P: misaki-rs 0.11.0 (misaki 0.9.4 parity) with a Paradee fallback
//! ported from paradee/g2p.py `_EnglishFallback` (see `lib.rs`).
//! Synthesis: same inputs/output as `tts-bench` (input_ids/speed/voice
//! -> waveform), 24 kHz mono float32 clamped to 16-bit WAV.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixListener;
use std::sync::Arc;
use std::time::Instant;

use ort::{session::Session, value::Tensor};

const SAMPLE_RATE: u32 = 24000;

fn voice_id(name: &str) -> Option<i64> {
    match name {
        "af_heart" => Some(0),
        "bf_isabella" => Some(1),
        "am_puck" => Some(2),
        "bm_fable" => Some(3),
        "hf_alpha" => Some(4),
        "hm_omega" => Some(5),
        "ff_siwis" => Some(6),
        "em_alex" => Some(7),
        _ => None,
    }
}

fn is_british(name: &str) -> bool {
    matches!(name, "bf_isabella" | "bm_fable")
}

fn is_english(name: &str) -> bool {
    matches!(
        name,
        "af_heart" | "bf_isabella" | "am_puck" | "bm_fable" | "hf_alpha" | "hm_omega" | "ff_siwis"
            | "em_alex"
    )
}

fn write_wav(path: &str, samples: &[f32]) -> Result<(), String> {
    let n = samples.len();
    let data_bytes = (n * 2) as u32;
    let mut f = std::fs::File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    let header: [u8; 44] = {
        let mut h = [0u8; 44];
        h[0..4].copy_from_slice(b"RIFF");
        h[4..8].copy_from_slice(&(36 + data_bytes).to_le_bytes());
        h[8..12].copy_from_slice(b"WAVE");
        h[12..16].copy_from_slice(b"fmt ");
        h[16..20].copy_from_slice(&16u32.to_le_bytes());
        h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
        h[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
        h[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
        h[28..32].copy_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
        h[32..34].copy_from_slice(&2u16.to_le_bytes()); // block align
        h[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits
        h[36..40].copy_from_slice(b"data");
        h[40..44].copy_from_slice(&data_bytes.to_le_bytes());
        h
    };
    f.write_all(&header).map_err(|e| format!("header {path}: {e}"))?;
    let mut buf = Vec::with_capacity(n * 2);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf).map_err(|e| format!("samples {path}: {e}"))?;
    f.flush().map_err(|e| format!("flush {path}: {e}"))?;
    Ok(())
}

struct Synth {
    session: Session,
    vocab: std::collections::HashMap<char, i64>,
}

impl Synth {
    fn new(env: &ort::environment::Environment, model_path: &str, vocab: std::collections::HashMap<char, i64>, threads: usize) -> Result<Self, String> {
        let session = Session::builder(env)
            .map_err(|e| format!("session builder: {e}"))?
            .with_intra_threads(threads.max(1))
            .map_err(|e| format!("intra threads: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("inter threads: {e}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| format!("opt level: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("load synth model {model_path}: {e}"))?;
        Ok(Self { session, vocab })
    }

    fn synthesize(&mut self, phoneme_chunks: &[String], voice: i64, speed: f32) -> Result<Vec<f32>, String> {
        let mut all: Vec<f32> = Vec::new();
        for (n, ps) in phoneme_chunks.iter().enumerate() {
            let ids = paradee_tts::chunk_ids(ps, &self.vocab);
            let t = ids.len() as i64;
            let input_ids = Tensor::from_array((vec![1i64, t], ids))
                .map_err(|e| format!("input_ids tensor: {e}"))?;
            let speed_t = Tensor::from_array((vec![1i64], vec![speed]))
                .map_err(|e| format!("speed tensor: {e}"))?;
            let voice_t = Tensor::from_array((vec![1i64], vec![voice]))
                .map_err(|e| format!("voice tensor: {e}"))?;
            let outputs = self
                .session
                .run(ort::inputs![
                    "input_ids" => input_ids,
                    "speed" => speed_t,
                    "voice" => voice_t,
                ])
                .map_err(|e| format!("synth run chunk {n}: {e}"))?;
            let (_shape, data) = outputs["waveform"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("extract waveform chunk {n}: {e}"))?;
            all.extend_from_slice(&data.to_vec());
        }
        Ok(all)
    }
}

enum Output {
    Socket(String),
    WaveFile(String),
}

fn parse_args() -> Result<(String, String, String, Output, usize), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut model = None;
    let mut config = None;
    let mut g2p_dir = None;
    let mut output = None;
    let mut threads: usize = 4;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { model = Some(args.get(i + 1).ok_or("--model needs value")?.clone()); i += 2; }
            "--config" => { config = Some(args.get(i + 1).ok_or("--config needs value")?.clone()); i += 2; }
            "--g2p" => { g2p_dir = Some(args.get(i + 1).ok_or("--g2p needs value")?.clone()); i += 2; }
            "--sock" | "--output" => {
                if output.is_some() { return Err("choose exactly one of --sock and --output".into()); }
                let path = args.get(i + 1).ok_or("missing output path")?.clone();
                output = Some(if args[i] == "--sock" { Output::Socket(path) } else { Output::WaveFile(path) });
                i += 2;
            }
            "--threads" => { threads = args.get(i + 1).ok_or("--threads needs value")?.parse().map_err(|_| "bad --threads")?; i += 2; }
            other => return Err(format!("unknown arg {other}")),
        }
    }
    Ok((
        model.ok_or("missing --model")?,
        config.ok_or("missing --config")?,
        g2p_dir.ok_or("missing --g2p")?,
        output.ok_or("missing --sock or --output")?,
        threads,
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (model, config, g2p_dir, output, threads) = parse_args().map_err(|e| format!("args: {e}"))?;
    let t0 = Instant::now();

    let env = ort::init()
        .with_name("paradee-tts")
        .build()
        .map_err(|e| format!("ort init: {e}"))?;

    // G2P data (lexicon) once.
    let g2p_json = format!("{g2p_dir}/g2p.json.gz");
    let g2p_onnx = format!("{g2p_dir}/g2p.onnx");
    let data = paradee_tts::ParadeeData::load(&g2p_json).map_err(|e| format!("paradee data: {e}"))?;

    // Single ORT environment for both G2P sessions and the synth session
    // (ort 2.0-rc.15 allows only one environment per process).
    let us_model = Arc::new(
        paradee_tts::G2pModel::new(&env, &g2p_onnx, &data, false, threads)
            .map_err(|e| format!("g2p US: {e}"))?,
    );
    let vocab = paradee_tts::load_vocab(&config).map_err(|e| format!("vocab: {e}"))?;
    let mut synth = Synth::new(&env, &model, vocab, threads).map_err(|e| format!("synth: {e}"))?;
    let us_g2p = paradee_tts::EnglishG2p::new(us_model, false);

    let sock = match output {
        Output::WaveFile(path) => {
            let mut text = String::new();
            std::io::stdin().read_to_string(&mut text)?;
            render(&text, &us_g2p, &mut synth, 0, 1.0, &path)?;
            return Ok(());
        }
        Output::Socket(path) => path,
    };
    let gb_model = Arc::new(
        paradee_tts::G2pModel::new(&env, &g2p_onnx, &data, true, threads)
            .map_err(|e| format!("g2p GB: {e}"))?,
    );
    let gb_g2p = paradee_tts::EnglishG2p::new(gb_model, true);

    eprintln!(
        "[daemon] ready model={model} config={config} g2p={g2p_dir} sock={sock} threads={threads} load_ms={:.1}",
        t0.elapsed().as_secs_f64() * 1000.0
    );

    // Bind socket.
    let _ = std::fs::remove_file(&sock);
    let listener = UnixListener::bind(&sock).map_err(|e| format!("bind {sock}: {e}"))?;
    let _ = std::fs::set_permissions(&sock, std::os::unix::fs::PermissionsExt::from_mode(0o777));

    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(e) => { eprintln!("[daemon] accept: {e}"); continue; }
        };
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(60)));
        handle(&mut stream, &us_g2p, &gb_g2p, &mut synth);
    }
    Ok(())
}

fn handle(stream: &mut std::os::unix::net::UnixStream, us_g2p: &paradee_tts::EnglishG2p, gb_g2p: &paradee_tts::EnglishG2p, synth: &mut Synth) {
    let wall0 = Instant::now();
    let mut reader = BufReader::new(&mut *stream);
    let mut header = String::new();
    if reader.read_line(&mut header).is_err() { return; }
    let parts: Vec<&str> = header.trim_end().split('\t').collect();
    if parts.len() != 4 {
        let _ = stream.write_all(b"ERR bad header\n");
        return;
    }
    let voice_name = parts[0];
    let speed: f32 = parts[1].parse().unwrap_or(1.0);
    let out_path = parts[2];
    let text_len: usize = parts[3].parse().unwrap_or(0);
    let mut text_bytes = vec![0u8; text_len];
    if reader.read_exact(&mut text_bytes).is_err() {
        let _ = stream.write_all(b"ERR read text\n");
        return;
    }
    let text = String::from_utf8_lossy(&text_bytes).into_owned();

    if !is_english(voice_name) {
        let _ = stream.write_all(b"ERR unsupported voice\n");
        return;
    }
    let voice = voice_id(voice_name).unwrap();
    let british = is_british(voice_name);
    let g2p = if british { gb_g2p } else { us_g2p };

    match render(&text, g2p, synth, voice, speed, out_path) {
        Ok((g2p_ms, synth_ms)) => {
            let wall_ms = wall0.elapsed().as_secs_f64() * 1000.0;
            let _ = writeln!(stream, "OK {g2p_ms:.3} {synth_ms:.3} {wall_ms:.3}");
        }
        Err(e) => { let _ = writeln!(stream, "ERR {e}"); }
    }
    let _ = stream.flush();
}

fn render(text: &str, g2p: &paradee_tts::EnglishG2p, synth: &mut Synth, voice: i64, speed: f32,
          output: &str) -> Result<(f64, f64), String> {
    let t_g2p = Instant::now();
    let chunks = paradee_tts::chunk_phonemes(text, |sent| g2p.phonemize(sent))
        .map_err(|e| format!("g2p: {e}"))?;
    let g2p_ms = t_g2p.elapsed().as_secs_f64() * 1000.0;
    if chunks.is_empty() {
        return Err("empty phonemes".into());
    }

    // Synthesis.
    let t_synth = Instant::now();
    let samples = synth.synthesize(&chunks, voice, speed).map_err(|e| format!("synth: {e}"))?;
    let synth_ms = t_synth.elapsed().as_secs_f64() * 1000.0;

    write_wav(output, &samples).map_err(|e| format!("wav: {e}"))?;
    Ok((g2p_ms, synth_ms))
}
