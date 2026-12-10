//! paradee-tts-client: one-shot client for paradee-tts-daemon.
//!
//! `paradee-tts-client tts SOCK VOICE OUTPUT.wav` — reads all of stdin as
//! text, sends it, prints `[client] wall=ms` to stderr, exit 0 on OK.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 || args[1] != "tts" {
        eprintln!("usage: {} tts SOCK VOICE OUTPUT.wav", args.first().map(|s| s.as_str()).unwrap_or("paradee-tts-client"));
        std::process::exit(2);
    }
    let sock = &args[2];
    // Map the live loop's Supertonic voice ids onto Paradee voices.
    let voice_owned: String = match args[3].as_str() {
        "F1" => "af_heart".to_string(),
        "M1" => "am_puck".to_string(),
        "F2" => "bf_isabella".to_string(),
        "M2" => "bm_fable".to_string(),
        other => other.to_string(),
    };
    let voice = voice_owned.as_str();
    // Validate voice early (daemon can't do non-EN voices).
    match voice {
        "af_heart" | "bf_isabella" | "am_puck" | "bm_fable" | "hf_alpha" | "hm_omega" | "ff_siwis" | "em_alex" | "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" => {}
        _ => match voice.parse::<i64>() {
            Ok(n) if (0..=7).contains(&n) => {}
            _ => { eprintln!("[client] unknown voice {voice}"); std::process::exit(2); }
        },
    }
    let out = &args[4];
    let speed = std::env::var("PARADEE_SPEED").unwrap_or_else(|_| "1.0".to_string());

    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap_or(0);

    let t0 = Instant::now();
    let mut stream = match UnixStream::connect(sock) {
        Ok(s) => s,
        Err(e) => { eprintln!("[client] connect {sock}: {e}"); std::process::exit(1); }
    };
    let header = format!("{voice}\t{speed}\t{out}\t{}\n", text.len());
    if stream.write_all(header.as_bytes()).is_err() { eprintln!("[client] write header"); std::process::exit(1); }
    if stream.write_all(text.as_bytes()).is_err() { eprintln!("[client] write text"); std::process::exit(1); }
    let mut resp = String::new();
    if stream.read_to_string(&mut resp).is_err() { eprintln!("[client] read response"); std::process::exit(1); }
    let wall = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!("[client] wall={wall:.1}ms resp={}", resp.trim());
    if resp.starts_with("OK") {
        std::process::exit(0);
    } else {
        eprintln!("[client] failed: {resp}");
        std::process::exit(1);
    }
}
