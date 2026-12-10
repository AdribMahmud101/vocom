//! g2p-check: host-side parity tool. Prints `sentence -> phonemes` for
//! lines on stdin (or a file given as argv[1]), one per line, tab
//! separated, so the output can be diffed against the Python Paradee
//! reference run under the same inputs.
//!
//! Usage: `g2p-check [--british] [file]`
//!   input lines: one sentence per line (raw, not JSON).

use std::io::{BufRead, BufReader};
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut british = false;
    let mut file: Option<String> = None;
    for a in std::env::args().skip(1) {
        if a == "--british" { british = true; } else { file = Some(a); }
    }
    let g2p_dir = std::env::var("PARADEE_G2P_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/home/adrib".into());
        format!("{home}/vocom/paradee-tts/assets")
    });
    let data = paradee_tts::ParadeeData::load(&format!("{g2p_dir}/g2p.json.gz"))?;
    let env = ort::init().with_name("g2p-check").build()?;
    let model = Arc::new(paradee_tts::G2pModel::new(
        &env,
        &format!("{g2p_dir}/g2p.onnx"),
        &data,
        british,
        4,
    )?);
    let reader: Box<dyn BufRead> = match &file {
        Some(f) => Box::new(BufReader::new(std::fs::File::open(f)?)),
        None => Box::new(BufReader::new(std::io::stdin())),
    };
    for line in reader.lines() {
        let line = line?;
        if line.is_empty() { continue; }
        let ph = paradee_tts::phonemize(model.clone(), british, &line)?;
        println!("{}\t{}", line, ph);
    }
    Ok(())
}
