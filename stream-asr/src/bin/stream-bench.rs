//! stream-bench — file-based bench client for stream-asr-daemon.
//!
//! Feeds a WAV to the daemon over its socket in 320 ms chunks (the loop's
//! batch size and the model's chunk mode), printing per-chunk partial
//! latency and endpoint behaviour, then a FINISH finalize time.
//!
//! Usage: stream-bench SOCKET_PATH WAV_PATH
//!        [--chunk-ms 320] [--pace realtime|burst] [--trailing-silence-ms N]
//!
//! Exit 0 on success. All output is line-oriented (grep-able).

use sherpa_onnx::Wave;
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::{Duration, Instant};

struct Args {
    socket: String,
    wav: String,
    chunk_ms: u32,
    realtime: bool,
    trailing_silence_ms: u32,
}

fn usage() -> &'static str {
    "usage: stream-bench SOCKET_PATH WAV_PATH [--chunk-ms 320] [--pace realtime|burst] [--trailing-silence-ms N]"
}

fn parse_args() -> Result<Args, String> {
    let mut it = env::args().skip(1);
    let socket = it.next().ok_or(usage())?;
    let wav = it.next().ok_or(usage())?;
    let mut chunk_ms = 320u32;
    let mut realtime = true;
    let mut trailing_silence_ms = 0u32;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--chunk-ms" => {
                chunk_ms = it
                    .next()
                    .ok_or("--chunk-ms needs a value")?
                    .parse()
                    .map_err(|_| "--chunk-ms must be an integer")?;
            }
            "--pace" => match it.next().ok_or("--pace needs a value")?.as_str() {
                "realtime" => realtime = true,
                "burst" => realtime = false,
                other => return Err(format!("bad --pace value: {other}")),
            },
            "--trailing-silence-ms" => {
                trailing_silence_ms = it
                    .next()
                    .ok_or("--trailing-silence-ms needs a value")?
                    .parse()
                    .map_err(|_| "--trailing-silence-ms must be an integer")?;
            }
            other => return Err(format!("unknown argument: {other}\n{}", usage())),
        }
    }
    if chunk_ms == 0 {
        return Err("CHUNK_MS must be >= 1".into());
    }
    Ok(Args {
        socket,
        wav,
        chunk_ms,
        realtime,
        trailing_silence_ms,
    })
}

fn parse_kv(line: &str) -> Option<(u32, f64, String)> {
    // P ep=<0|1> dms=<float> partial=<text>
    let ep = line
        .split_whitespace()
        .find_map(|t| t.strip_prefix("ep="))?
        .parse::<u32>()
        .ok()?;
    let dms = line
        .split_whitespace()
        .find_map(|t| t.strip_prefix("dms="))?
        .parse::<f64>()
        .ok()?;
    let partial = line.split("partial=").nth(1).unwrap_or("").to_string();
    Some((ep, dms, partial))
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let mut conn = UnixStream::connect(&args.socket)
        .map_err(|e| format!("connect {}: {e}", args.socket))?;
    let mut reader = BufReader::new(conn.try_clone().map_err(|e| e.to_string())?);

    let wave = Wave::read(&args.wav).ok_or_else(|| format!("cannot read WAV: {}", args.wav))?;
    let sample_rate = wave.sample_rate();
    let f32s = wave.samples().to_vec();
    drop(wave);
    let audio_ms_total = f32s.len() as f64 * 1000.0 / sample_rate as f64;
    println!(
        "[cfg] socket={} wav={} sample_rate={} samples={} audio_ms={:.1} chunk_ms={} trailing_silence_ms={}",
        args.socket, args.wav, sample_rate, f32s.len(), audio_ms_total, args.chunk_ms, args.trailing_silence_ms
    );

    let t0 = Instant::now();
    conn.write_all(b"RESET\n")
        .and_then(|_| conn.flush())
        .map_err(|e| e.to_string())?;
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| e.to_string())?;
    println!("[reset] ack={}", line.trim());

    let chunk_samples = ((sample_rate as u64 * args.chunk_ms as u64) / 1000) as usize;
    if chunk_samples == 0 {
        return Err("chunk size in samples is zero".into());
    }

    let mut endpoint_events: Vec<String> = Vec::new();
    let mut total_samples = f32s.len();
    if args.trailing_silence_ms > 0 {
        total_samples += (sample_rate as u64 * args.trailing_silence_ms as u64 / 1000) as usize;
    }
    let total_chunks = total_samples.div_ceil(chunk_samples);
    let mut fed = 0usize;
    let mut idx = 0usize;
    let mut prev_ep: u32 = 0;
    let mut decode_ms_max = 0.0f64;
    let mut decode_ms_sum = 0.0f64;
    let mut decode_n = 0usize;

    while fed < total_samples {
        idx += 1;
        let end = (fed + chunk_samples).min(total_samples);
        // Zero-pad past the end of file: this is the appended trailing silence.
        let mut pcm: Vec<u8> = Vec::with_capacity((end - fed) * 2);
        for i in fed..end {
            let v = if i < f32s.len() {
                (f32s[i] * 32767.0).round().clamp(-32768.0, 32767.0) as i16
            } else {
                0i16
            };
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let audio_clock_ms = end as f64 * 1000.0 / sample_rate as f64;
        if args.realtime {
            let target = Duration::from_secs_f64(audio_clock_ms / 1000.0);
            let elapsed = t0.elapsed();
            if target > elapsed {
                std::thread::sleep(target - elapsed);
            }
        }
        let t_chunk = Instant::now();
        conn.write_all(format!("AUDIO {}\n", pcm.len()).as_bytes())
            .map_err(|e| e.to_string())?;
        conn.write_all(&pcm).map_err(|e| e.to_string())?;
        conn.flush().map_err(|e| e.to_string())?;
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("daemon closed connection".into());
        }
        let wall_ms = t_chunk.elapsed().as_secs_f64() * 1000.0;
        let (ep, dms, partial) = parse_kv(line.trim())
            .ok_or_else(|| format!("bad P response: {}", line.trim()))?;
        if dms > decode_ms_max {
            decode_ms_max = dms;
        }
        decode_ms_sum += dms;
        decode_n += 1;
        if ep == 1 && prev_ep == 0 {
            endpoint_events.push(format!(
                "audio_ms={:.0} chunk={}",
                audio_clock_ms, idx
            ));
        }
        prev_ep = ep;
        let tail: String = partial.chars().rev().take(48).collect::<String>()
            .chars().rev().collect();
        println!(
            "[chunk] idx={} total={} audio_end_ms={:.0} dms={:.1} wall_ms={:.1} ep={} plen={} tail={:?}",
            idx, total_chunks, audio_clock_ms, dms, wall_ms, ep, partial.chars().count(), tail
        );
        fed = end;
    }

    let t_fin = Instant::now();
    conn.write_all(b"FINISH\n")
        .and_then(|_| conn.flush())
        .map_err(|e| e.to_string())?;
    line.clear();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    let fin_wall = t_fin.elapsed().as_secs_f64() * 1000.0;
    println!("[finish] resp={:?} wall_ms={:.1}", line.trim(), fin_wall);

    let avg = if decode_n > 0 { decode_ms_sum / decode_n as f64 } else { 0.0 };
    println!(
        "[summary] chunks={} dms_avg={:.1} dms_max={:.1} endpoint_events={} {:?}",
        idx, avg, decode_ms_max,
        endpoint_events.len(), endpoint_events
    );
    println!("[done] wall_ms={:.1}", t0.elapsed().as_secs_f64() * 1000.0);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[fail] {e}");
            ExitCode::FAILURE
        }
    }
}
