use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig, Wave};
use std::{env, path::Path, process::ExitCode};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let model_dir = args.next().ok_or("usage: vocom-asr MODEL_DIR WAV_FILE")?;
    let audio = args.next().ok_or("usage: vocom-asr MODEL_DIR WAV_FILE")?;
    if args.next().is_some() {
        return Err("usage: vocom-asr MODEL_DIR WAV_FILE".into());
    }
    let path = |name: &str| -> Result<String, Box<dyn std::error::Error>> {
        let p = Path::new(&model_dir).join(name);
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
    let wave = Wave::read(&audio).ok_or("could not read mono WAV file")?;
    let recognizer = OfflineRecognizer::create(&config).ok_or("could not initialize Parakeet")?;
    let stream = recognizer.create_stream();
    stream.accept_waveform(wave.sample_rate(), wave.samples());
    recognizer.decode(&stream);
    let result = stream
        .get_result()
        .ok_or("could not read recognition result")?;
    println!("{}", result.text);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
