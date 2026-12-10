use std::f32::consts::PI;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::time::Instant;

use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::{Tensor, ValueType};

const SR: usize = 16000;
const HOP: usize = 128;
const NFFT: usize = 512;
const PAD: usize = 256;
const SAMPLE_LEN: usize = 3 * SR; // 48,000 samples (3.0 s at 16 kHz)
const GAIN: f32 = -0.5;
const EMB_MAGIC: &[u8; 5] = b"VEMB\x01";

struct RawTensor {
    shape: Vec<i64>,
    data: Vec<f32>,
}

struct VoiceEmbed {
    enroll_n: RawTensor,
    k: RawTensor,
    v: RawTensor,
}

impl RawTensor {
    fn write_to(&self, w: &mut impl Write) -> Result<(), String> {
        let rank = self.shape.len() as u32;
        w.write_all(&rank.to_le_bytes()).map_err(|e| e.to_string())?;
        for &d in &self.shape {
            w.write_all(&d.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        let len = self.data.len() as u64;
        w.write_all(&len.to_le_bytes()).map_err(|e| e.to_string())?;
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.data.as_ptr() as *const u8, self.data.len() * 4)
        };
        w.write_all(bytes).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn read_from(r: &mut impl Read) -> Result<Self, String> {
        let mut u32b = [0u8; 4];
        r.read_exact(&mut u32b).map_err(|e| e.to_string())?;
        let rank = u32::from_le_bytes(u32b) as usize;
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            let mut i64b = [0u8; 8];
            r.read_exact(&mut i64b).map_err(|e| e.to_string())?;
            shape.push(i64::from_le_bytes(i64b));
        }
        let mut u64b = [0u8; 8];
        r.read_exact(&mut u64b).map_err(|e| e.to_string())?;
        let len = u64::from_le_bytes(u64b) as usize;
        let mut bytes = vec![0u8; len * 4];
        r.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let mut data = Vec::with_capacity(len);
        for chunk in bytes.chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self { shape, data })
    }

    fn to_ort_tensor(&self) -> Result<Tensor<f32>, String> {
        Tensor::from_array((self.shape.clone(), self.data.clone()))
            .map_err(|e| format!("tensor from array: {e}"))
    }
}

impl VoiceEmbed {
    fn save(&self, path: &Path) -> Result<(), String> {
        let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        f.write_all(EMB_MAGIC).map_err(|e| e.to_string())?;
        self.enroll_n.write_to(&mut f)?;
        self.k.write_to(&mut f)?;
        self.v.write_to(&mut f)?;
        f.flush().map_err(|e| e.to_string())?;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        Ok(())
    }

    fn load(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut magic = [0u8; 5];
        f.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
        if &magic != EMB_MAGIC {
            return Err("invalid voice embedding file".to_string());
        }
        let enroll_n = RawTensor::read_from(&mut f)?;
        let k = RawTensor::read_from(&mut f)?;
        let v = RawTensor::read_from(&mut f)?;
        Ok(Self { enroll_n, k, v })
    }
}

fn hann_win2() -> [f32; NFFT] {
    let mut w = [0f32; NFFT];
    for (i, slot) in w.iter_mut().enumerate() {
        let h = 0.5 - 0.5 * (2.0 * PI * i as f32 / NFFT as f32).cos();
        *slot = h * h;
    }
    w
}

/// Read a mono 16-bit PCM WAV file and return (sample_rate, f32 samples in [-1, 1]).
fn read_wav_mono(path: &Path) -> Result<(u32, Vec<f32>), String> {
    let wav = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err("invalid WAV header".to_string());
    }
    let mut off = 12usize;
    let mut rate = 0u32;
    let mut channels = 1u16;
    let mut bits = 16u16;
    while off + 8 <= wav.len() {
        let tag = &wav[off..off + 4];
        let size = u32::from_le_bytes([wav[off + 4], wav[off + 5], wav[off + 6], wav[off + 7]]) as usize;
        let start = off + 8;
        if start + size > wav.len() {
            break;
        }
        if tag == b"fmt " && size >= 16 {
            channels = u16::from_le_bytes([wav[start + 2], wav[start + 3]]);
            rate = u32::from_le_bytes([wav[start + 4], wav[start + 5], wav[start + 6], wav[start + 7]]);
            bits = u16::from_le_bytes([wav[start + 14], wav[start + 15]]);
        } else if tag == b"data" {
            if bits != 16 || rate == 0 {
                return Err(format!("unsupported WAV format: rate={rate} bits={bits}"));
            }
            let frame_bytes = 2 * channels as usize;
            let n_frames = size / frame_bytes;
            let mut out = Vec::with_capacity(n_frames);
            for i in 0..n_frames {
                let mut acc = 0.0f32;
                for ch in 0..channels as usize {
                    let p = start + i * frame_bytes + ch * 2;
                    let s = i16::from_le_bytes([wav[p], wav[p + 1]]);
                    acc += s as f32 / 32768.0;
                }
                out.push(acc / channels as f32);
            }
            return Ok((rate, out));
        }
        off = start + size + (size & 1);
    }
    Err("missing data chunk".to_string())
}

fn write_wav_mono(path: &Path, rate: u32, samples: &[f32]) -> Result<(), String> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(36 + data_bytes).to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes());
    h[22..24].copy_from_slice(&1u16.to_le_bytes());
    h[24..28].copy_from_slice(&rate.to_le_bytes());
    h[28..32].copy_from_slice(&(rate * 2).to_le_bytes());
    h[32..34].copy_from_slice(&2u16.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    f.write_all(&h).map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf).map_err(|e| e.to_string())?;
    Ok(())
}

/// Linear resampler for arbitrary sample rates (44.1 kHz <-> 16 kHz).
fn resample_linear(input: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    if in_rate == out_rate || input.is_empty() {
        return input.to_vec();
    }
    let out_len = ((input.len() as u64 * out_rate as u64) / in_rate as u64) as usize;
    let mut out = Vec::with_capacity(out_len);
    let ratio = in_rate as f64 / out_rate as f64;
    for i in 0..out_len {
        let src = i as f64 * ratio;
        let idx = src.floor() as usize;
        let frac = (src - idx as f64) as f32;
        let a = input[idx.min(input.len() - 1)];
        let b = input[(idx + 1).min(input.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

/// Select the loudest 3.0 s window in the first 30 s (matching VoxLock fit_sample).
fn fit_sample(samples: &[f32]) -> Result<Vec<f32>, String> {
    if samples.len() < SAMPLE_LEN {
        return Err(format!(
            "enrollment audio must be at least 3.0 s (got {:.2} s)",
            samples.len() as f32 / SR as f32
        ));
    }
    if samples.len() == SAMPLE_LEN {
        return Ok(samples.to_vec());
    }
    let limit = samples.len().min(30 * SR);
    let n_frames = limit / 160;
    let win_frames = SAMPLE_LEN / 160; // 300 frames
    let mut energies = vec![0.0f64; n_frames];
    for i in 0..n_frames {
        let mut s = 0.0f64;
        for &v in &samples[i * 160..(i + 1) * 160] {
            s += (v as f64) * (v as f64);
        }
        energies[i] = s / 160.0;
    }
    let mut sum: f64 = energies[..win_frames].iter().sum();
    let mut best_sum = sum;
    let mut best_start = 0usize;
    for i in win_frames..n_frames {
        sum += energies[i] - energies[i - win_frames];
        if sum > best_sum {
            best_sum = sum;
            best_start = i + 1 - win_frames;
        }
    }
    let st = best_start * 160;
    Ok(samples[st..st + SAMPLE_LEN].to_vec())
}

struct TseStream {
    session: Session,
    voice: VoiceEmbed,
    state_shape: Vec<i64>,
    h: Vec<f32>,
    c: Vec<f32>,
    win2: [f32; NFFT],
    head: Vec<f32>,
    buf: Option<Vec<f32>>,
    ola: Vec<f32>,
    env: Vec<f32>,
    dropped: usize,
    n_in: usize,
    n_out: usize,
}

impl TseStream {
    fn new(session: Session, voice: VoiceEmbed) -> Result<Self, String> {
        let state_shape = Self::extract_state_shape(&session)?;
        let state_len: usize = state_shape.iter().map(|&d| d as usize).product();
        Ok(Self {
            session,
            voice,
            state_shape,
            h: vec![0.0f32; state_len],
            c: vec![0.0f32; state_len],
            win2: hann_win2(),
            head: Vec::new(),
            buf: None,
            ola: vec![0.0f32; NFFT],
            env: vec![0.0f32; NFFT],
            dropped: 0,
            n_in: 0,
            n_out: 0,
        })
    }

    fn extract_state_shape(session: &Session) -> Result<Vec<i64>, String> {
        for inp in session.inputs() {
            if inp.name() == "h" {
                if let ValueType::Tensor { shape, .. } = inp.dtype() {
                    let dims: Vec<i64> = shape.iter().copied().collect();
                    if dims.iter().all(|&d| d > 0) {
                        return Ok(dims);
                    }
                }
            }
        }
        Err("could not determine static shape of input 'h'".to_string())
    }

    fn reset_all(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.reset_segment();
    }

    fn reset_segment(&mut self) {
        self.head.clear();
        self.buf = None;
        self.ola.clear();
        self.ola.resize(NFFT, 0.0);
        self.env.clear();
        self.env.resize(NFFT, 0.0);
        self.dropped = 0;
        self.n_in = 0;
        self.n_out = 0;
    }

    fn run_frames(&mut self, frames_per_run: usize) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        while let Some(buf) = self.buf.as_mut() {
            if buf.len() < NFFT {
                break;
            }
            let avail = 1 + (buf.len() - NFFT) / HOP;
            let k = frames_per_run.min(avail);
            let seg_len = (k - 1) * HOP + NFFT;
            let seg = buf[..seg_len].to_vec();

            let wav_t = Tensor::from_array((vec![1i64, seg_len as i64], seg))
                .map_err(|e| format!("wav tensor: {e}"))?;
            let en_t = self.voice.enroll_n.to_ort_tensor()?;
            let k_t = self.voice.k.to_ort_tensor()?;
            let v_t = self.voice.v.to_ort_tensor()?;
            let h_t = Tensor::from_array((self.state_shape.clone(), self.h.clone()))
                .map_err(|e| format!("h tensor: {e}"))?;
            let c_t = Tensor::from_array((self.state_shape.clone(), self.c.clone()))
                .map_err(|e| format!("c tensor: {e}"))?;

            let outputs = self
                .session
                .run(ort::inputs![
                    "wav" => wav_t,
                    "enroll_n" => en_t,
                    "k" => k_t,
                    "v" => v_t,
                    "h" => h_t,
                    "c" => c_t,
                ])
                .map_err(|e| format!("chunk run: {e}"))?;

            let (_fr_shape, fr_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("extract frames: {e}"))?;
            let (_h_shape, h_data) = outputs[1]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("extract h: {e}"))?;
            let (_c_shape, c_data) = outputs[2]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("extract c: {e}"))?;

            self.h.copy_from_slice(h_data);
            self.c.copy_from_slice(c_data);

            let done = k * HOP;
            self.ola.resize(self.ola.len() + done, 0.0);
            self.env.resize(self.env.len() + done, 0.0);
            for j in 0..k {
                let base = j * HOP;
                let fr_off = j * NFFT;
                for n in 0..NFFT {
                    self.ola[base + n] += fr_data[fr_off + n];
                    self.env[base + n] += self.win2[n];
                }
            }
            let cut = self.dropped.min(done);
            self.dropped -= cut;
            for i in cut..done {
                let denom = if self.env[i] > 1e-11 { self.env[i] } else { 1.0 };
                out.push((self.ola[i] / denom) * GAIN);
            }
            self.ola.drain(..done);
            self.env.drain(..done);
            buf.drain(..done);
        }
        Ok(out)
    }

    fn push(&mut self, chunk: &[f32], frames_per_run: usize) -> Result<Vec<f32>, String> {
        self.n_in += chunk.len();
        if self.buf.is_none() {
            self.head.extend_from_slice(chunk);
            if self.head.len() <= PAD {
                return Ok(Vec::new());
            }
            let mut padded = Vec::with_capacity(PAD + self.head.len());
            for i in (1..=PAD).rev() {
                padded.push(self.head[i]);
            }
            padded.extend_from_slice(&self.head);
            self.head.clear();
            self.buf = Some(padded);
            self.dropped = PAD;
        } else if let Some(buf) = self.buf.as_mut() {
            buf.extend_from_slice(chunk);
        }
        let y = self.run_frames(frames_per_run)?;
        self.n_out += y.len();
        Ok(y)
    }

    fn flush(&mut self) -> Result<Vec<f32>, String> {
        let Some(mut buf) = self.buf.take() else {
            self.reset_segment();
            return Ok(Vec::new());
        };
        let blen = buf.len();
        if blen > PAD + 1 {
            for i in (blen - PAD - 1..blen - 1).rev() {
                buf.push(buf[i]);
            }
        } else {
            buf.resize(blen + PAD, 0.0);
        }
        if buf.len() >= NFFT {
            let nfr = 1 + (buf.len() - NFFT) / HOP;
            let need = (nfr - 1) * HOP + NFFT;
            if buf.len() < need {
                buf.resize(need, 0.0);
            }
        }
        self.buf = Some(buf);
        let mut y = self.run_frames(100)?;
        for i in 0..self.ola.len() {
            let denom = if self.env[i] > 1e-11 { self.env[i] } else { 1.0 };
            y.push((self.ola[i] / denom) * GAIN);
        }
        let want = self.n_in.saturating_sub(self.n_out);
        y.truncate(want);
        self.reset_segment();
        Ok(y)
    }
}

fn build_session(env: &ort::environment::Environment, model_path: &str, threads: usize) -> Result<Session, String> {
    let mut builder = Session::builder(env)
        .map_err(|e| format!("session builder: {e}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| format!("intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("inter threads: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("opt level: {e}"))?;
    if threads != 1 {
        builder = builder
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(|e| format!("allow_spinning: {e}"))?;
    }
    builder
        .commit_from_file(model_path)
        .map_err(|e| format!("load {model_path}: {e}"))
}

fn cmd_enroll(model: &str, wav_path: &str, out_path: &str, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (rate, raw) = read_wav_mono(Path::new(wav_path))?;
    let audio_16k = resample_linear(&raw, rate, SR as u32);
    let sample = fit_sample(&audio_16k)?;

    let env = ort::init().with_name("vocom-tse-enroll").build().map_err(|e| e.to_string())?;
    let mut session = build_session(&env, model, threads)?;
    let enroll_t = Tensor::from_array((vec![1i64, sample.len() as i64], sample))
        .map_err(|e| format!("enroll tensor: {e}"))?;
    let outputs = session
        .run(ort::inputs!["enroll" => enroll_t])
        .map_err(|e| format!("enroll run: {e}"))?;

    let mut tensors = Vec::with_capacity(3);
    for idx in 0..3 {
        let (shape, data) = outputs[idx]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract output {idx}: {e}"))?;
        tensors.push(RawTensor {
            shape: shape.iter().copied().collect(),
            data: data.to_vec(),
        });
    }
    let mut it = tensors.into_iter();
    let emb = VoiceEmbed {
        enroll_n: it.next().unwrap(),
        k: it.next().unwrap(),
        v: it.next().unwrap(),
    };
    emb.save(Path::new(out_path))?;
    eprintln!(
        "Enrolled {} (rate={}Hz -> 16kHz 3.0s) to {} in {} ms (enroll_n={:?}, k={:?}, v={:?})",
        wav_path,
        rate,
        out_path,
        t0.elapsed().as_millis(),
        emb.enroll_n.shape,
        emb.k.shape,
        emb.v.shape
    );
    Ok(())
}

fn cmd_bench(
    model: &str,
    emb_path: &str,
    wav_path: &str,
    out_path: Option<&str>,
    threads: usize,
    frames: usize,
) -> Result<(), String> {
    let t_load = Instant::now();
    let emb = VoiceEmbed::load(Path::new(emb_path))?;
    let (rate, raw) = read_wav_mono(Path::new(wav_path))?;
    let audio_16k = resample_linear(&raw, rate, SR as u32);

    let env = ort::init().with_name("vocom-tse-bench").build().map_err(|e| e.to_string())?;
    let session = build_session(&env, model, threads)?;
    let load_ms = t_load.elapsed().as_millis();
    let mut stream = TseStream::new(session, emb)?;

    let chunk_samples = frames * HOP; // e.g., 4 * 128 = 512 samples = 32 ms
    let mut all_out = Vec::with_capacity(audio_16k.len());
    let mut chunk_times_ms = Vec::new();

    let t_all = Instant::now();
    for chunk in audio_16k.chunks(chunk_samples) {
        let tc = Instant::now();
        let y = stream.push(chunk, frames)?;
        chunk_times_ms.push(tc.elapsed().as_secs_f64() * 1000.0);
        all_out.extend_from_slice(&y);
    }
    let tail = stream.flush()?;
    all_out.extend_from_slice(&tail);
    let wall_ms = t_all.elapsed().as_secs_f64() * 1000.0;
    let audio_ms = audio_16k.len() as f64 * 1000.0 / SR as f64;
    let rtf = wall_ms / audio_ms;

    chunk_times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let avg = chunk_times_ms.iter().sum::<f64>() / chunk_times_ms.len().max(1) as f64;
    let p95 = chunk_times_ms
        .get((chunk_times_ms.len() as f64 * 0.95) as usize)
        .copied()
        .unwrap_or(0.0);
    let max = chunk_times_ms.last().copied().unwrap_or(0.0);

    let in_rms = (audio_16k.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / audio_16k.len().max(1) as f64).sqrt();
    let out_rms = (all_out.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / all_out.len().max(1) as f64).sqrt();

    println!(
        "TSE bench: load={}ms threads={} chunk={}ms ({} frames) audio={:.0}ms wall={:.1}ms RTF={:.3} chunk_ms(avg={:.2} p95={:.2} max={:.2}) rms(in={:.4} out={:.4})",
        load_ms,
        threads,
        chunk_samples * 1000 / SR,
        frames,
        audio_ms,
        wall_ms,
        rtf,
        avg,
        p95,
        max,
        in_rms,
        out_rms
    );

    if let Some(out) = out_path {
        write_wav_mono(Path::new(out), SR as u32, &all_out)?;
        println!("Wrote isolated WAV to {out}");
    }
    Ok(())
}

fn peer_allowed(stream: &UnixStream) -> bool {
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

/// Persistent Unix-socket TSE daemon.
/// Wire protocol (binary, 44.1 kHz mono PCM16LE):
///   Client -> Server: [u32 BE byte_len][byte_len bytes PCM16LE]  (byte_len == 0 resets state)
///   Server -> Client: [u32 BE out_byte_len][out_byte_len bytes isolated PCM16LE]
fn cmd_serve(model: &str, emb_path: &str, sock_path: &str, threads: usize) -> Result<(), String> {
    const IN_RATE: u32 = 44100;
    let t0 = Instant::now();
    let emb = VoiceEmbed::load(Path::new(emb_path))?;
    let env = ort::init().with_name("vocom-tse").build().map_err(|e| e.to_string())?;
    let session = build_session(&env, model, threads)?;
    let mut stream = TseStream::new(session, emb)?;

    if let Err(e) = fs::remove_file(sock_path) {
        if e.kind() != std::io::ErrorKind::NotFound {
            return Err(format!("remove {sock_path}: {e}"));
        }
    }
    let listener = UnixListener::bind(sock_path).map_err(|e| format!("bind {sock_path}: {e}"))?;
    fs::set_permissions(sock_path, fs::Permissions::from_mode(0o666))
        .map_err(|e| format!("chmod {sock_path}: {e}"))?;
    eprintln!(
        "vocom-tse ready in {} ms on {} (threads={})",
        t0.elapsed().as_millis(),
        sock_path,
        threads
    );

    for incoming in listener.incoming() {
        let mut conn = match incoming {
            Ok(c) => c,
            Err(e) => {
                eprintln!("accept error: {e}");
                continue;
            }
        };
        if !peer_allowed(&conn) {
            continue;
        }
        stream.reset_all();
        let mut sz_buf = [0u8; 4];
        loop {
            if conn.read_exact(&mut sz_buf).is_err() {
                break;
            }
            let nbytes = u32::from_be_bytes(sz_buf) as usize;
            if nbytes == 0 {
                stream.reset_all();
                let _ = conn.write_all(&0u32.to_be_bytes());
                continue;
            }
            if nbytes > 65536 || nbytes % 2 != 0 {
                break;
            }
            let mut raw = vec![0u8; nbytes];
            if conn.read_exact(&mut raw).is_err() {
                break;
            }
            let mut in_44k = Vec::with_capacity(nbytes / 2);
            for ch in raw.chunks_exact(2) {
                in_44k.push(i16::from_le_bytes([ch[0], ch[1]]) as f32 / 32768.0);
            }
            let in_16k = resample_linear(&in_44k, IN_RATE, SR as u32);
            let out_16k = match stream.push(&in_16k, 16) {
                Ok(y) => y,
                Err(e) => {
                    eprintln!("TSE push error: {e}");
                    break;
                }
            };
            let out_44k = resample_linear(&out_16k, SR as u32, IN_RATE);
            let mut out_bytes = Vec::with_capacity(out_44k.len() * 2);
            for s in out_44k {
                let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                out_bytes.extend_from_slice(&v.to_le_bytes());
            }
            if conn.write_all(&(out_bytes.len() as u32).to_be_bytes()).is_err()
                || conn.write_all(&out_bytes).is_err()
            {
                break;
            }
        }
    }
    Ok(())
}

fn flag_val<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].as_str())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage:\n  vocom-tse enroll --model enroll.onnx --wav owner.wav --out owner.emb [--threads 4]\n  vocom-tse bench  --model chunk_int8_full.onnx --emb owner.emb --wav mix.wav [--out iso.wav] [--threads 4] [--frames 4]\n  vocom-tse serve  --model chunk_int8_full.onnx --emb owner.emb --sock tse.sock [--threads 4]");
        std::process::exit(2);
    }
    let threads: usize = flag_val(&args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let res = match args[1].as_str() {
        "enroll" => {
            let model = flag_val(&args, "--model").unwrap_or("");
            let wav = flag_val(&args, "--wav").unwrap_or("");
            let out = flag_val(&args, "--out").unwrap_or("");
            cmd_enroll(model, wav, out, threads)
        }
        "bench" => {
            let model = flag_val(&args, "--model").unwrap_or("");
            let emb = flag_val(&args, "--emb").unwrap_or("");
            let wav = flag_val(&args, "--wav").unwrap_or("");
            let out = flag_val(&args, "--out");
            let frames: usize = flag_val(&args, "--frames")
                .and_then(|s| s.parse().ok())
                .unwrap_or(4);
            cmd_bench(model, emb, wav, out, threads, frames)
        }
        "serve" => {
            let model = flag_val(&args, "--model").unwrap_or("");
            let emb = flag_val(&args, "--emb").unwrap_or("");
            let sock = flag_val(&args, "--sock").unwrap_or("/data/local/tmp/stream-asr/tse.sock");
            cmd_serve(model, emb, sock, threads)
        }
        other => Err(format!("unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("vocom-tse error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fit_sample_picks_loudest_window() {
        let mut audio = vec![0.01f32; 6 * SR];
        for s in &mut audio[2 * SR..5 * SR] {
            *s = 0.5;
        }
        let picked = fit_sample(&audio).unwrap();
        assert_eq!(picked.len(), SAMPLE_LEN);
        let avg: f32 = picked.iter().sum::<f32>() / picked.len() as f32;
        assert!(avg > 0.49, "expected loudest 3s window, got avg={avg}");
    }

    #[test]
    fn test_voice_embed_roundtrip() {
        let path = std::env::temp_dir().join("vocom-tse-emb-test.emb");
        let emb = VoiceEmbed {
            enroll_n: RawTensor { shape: vec![257, 2], data: vec![1.0, 2.0, 3.0, 4.0] },
            k: RawTensor { shape: vec![1, 2], data: vec![0.25, -0.5] },
            v: RawTensor { shape: vec![1, 2], data: vec![0.75, 0.125] },
        };
        emb.save(&path).unwrap();
        let loaded = VoiceEmbed::load(&path).unwrap();
        assert_eq!(loaded.enroll_n.shape, vec![257, 2]);
        assert_eq!(loaded.enroll_n.data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(loaded.k.data, vec![0.25, -0.5]);
        assert_eq!(loaded.v.data, vec![0.75, 0.125]);
        let _ = fs::remove_file(&path);
    }
}
