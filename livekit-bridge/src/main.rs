use std::{borrow::Cow, env, io::Cursor, time::Duration};

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use livekit::{
    prelude::*,
    webrtc::{
        audio_frame::AudioFrame,
        audio_source::{native::NativeAudioSource, AudioSourceOptions, RtcAudioSource},
        audio_stream::native::NativeAudioStream,
    },
};

const MIC_RATE: u32 = 16_000;
const REPLY_RATE: u32 = 24_000;
const MAX_REPLY_BYTES: usize = 8 * 1024 * 1024;

#[tokio::main]
async fn main() -> Result<()> {
    let url = env::var("LIVEKIT_URL").context("set LIVEKIT_URL")?;
    let token = env::var("LIVEKIT_TOKEN").context("set LIVEKIT_TOKEN")?;
    let client_identity = env::var("VOCOM_CLIENT_ID").context("set VOCOM_CLIENT_ID")?;
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let (room, mut events) = Room::connect(&url, &token, RoomOptions::default()).await?;
    let source = NativeAudioSource::new(AudioSourceOptions::default(), REPLY_RATE, 1, 40);
    let reply =
        LocalAudioTrack::create_audio_track("vocom-reply", RtcAudioSource::Native(source.clone()));
    room.local_participant()
        .publish_track(LocalTrack::Audio(reply), TrackPublishOptions::default())
        .await?;

    while let Some(event) = events.recv().await {
        match event {
            RoomEvent::TrackSubscribed {
                track: RemoteTrack::Audio(track),
                publication,
                participant,
            } if participant.identity().as_str() == client_identity
                && publication.source() == TrackSource::Microphone =>
            {
                let stream = NativeAudioStream::new(track.rtc_track(), MIC_RATE as i32, 1);
                println!("Microphone subscribed");
                if !run_microphone(stream, &source, &http, &mut events, publication.sid()).await {
                    break;
                }
                println!("Microphone ended");
            }
            RoomEvent::Disconnected { .. } => break,
            _ => {}
        }
    }
    room.close().await?;
    Ok(())
}

async fn run_microphone(
    mut stream: NativeAudioStream,
    source: &NativeAudioSource,
    http: &reqwest::Client,
    events: &mut tokio::sync::mpsc::UnboundedReceiver<RoomEvent>,
    track_sid: TrackSid,
) -> bool {
    let mut turn = endpoint::Endpoint::default();
    let mut reply = None;
    let room_open = loop {
        let frame = tokio::select! {
            frame = stream.next() => frame,
            event = events.recv() => match event {
                None | Some(RoomEvent::Disconnected { .. }) => break false,
                Some(RoomEvent::TrackUnsubscribed { publication, .. })
                    if publication.sid() == track_sid => break true,
                _ => continue,
            },
            result = async { reply.as_mut().expect("active reply").await }, if reply.is_some() => {
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => eprintln!("Turn failed: {error:#}"),
                    Err(error) => eprintln!("Reply task failed: {error}"),
                }
                reply = None;
                continue;
            }
        };
        let Some(frame) = frame else { break true };
        match turn.push(&frame.data) {
            endpoint::Event::Start => stop_reply(&mut reply, source).await,
            endpoint::Event::End(pcm) => {
                stop_reply(&mut reply, source).await;
                let source = source.clone();
                let http = http.clone();
                reply = Some(tokio::spawn(async move {
                    let samples = request_reply(&http, pcm).await?;
                    for chunk in samples.chunks(REPLY_RATE as usize / 100) {
                        source
                            .capture_frame(&AudioFrame {
                                data: Cow::Borrowed(chunk),
                                sample_rate: REPLY_RATE,
                                num_channels: 1,
                                samples_per_channel: chunk.len() as u32,
                            })
                            .await?;
                    }
                    Ok(())
                }));
            }
            endpoint::Event::None => {}
        }
    };
    stop_reply(&mut reply, source).await;
    room_open
}

async fn stop_reply(
    reply: &mut Option<tokio::task::JoinHandle<Result<()>>>,
    source: &NativeAudioSource,
) {
    if let Some(task) = reply.take() {
        task.abort();
        let _ = task.await;
    }
    source.clear_buffer();
}

async fn request_reply(http: &reqwest::Client, pcm: Vec<i16>) -> Result<Vec<i16>> {
    let mut output = Cursor::new(Vec::new());
    {
        let mut wav = hound::WavWriter::new(&mut output, wav_spec(MIC_RATE))?;
        for sample in pcm {
            wav.write_sample(sample)?;
        }
        wav.finalize()?;
    }
    let mut response = http
        .post("http://127.0.0.1:18080/turn")
        .header("Origin", "http://127.0.0.1:18080")
        .header("Content-Type", "audio/wav")
        .body(output.into_inner())
        .send()
        .await?
        .error_for_status()?;
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > MAX_REPLY_BYTES - bytes.len() {
            bail!("reply WAV exceeds byte limit");
        }
        bytes.extend_from_slice(&chunk);
    }
    let mut wav = hound::WavReader::new(Cursor::new(bytes.as_slice()))?;
    if wav.spec() != wav_spec(REPLY_RATE) || wav.duration() as usize > bytes.len() / 2 {
        bail!("invalid or unsupported reply WAV");
    }
    Ok(wav
        .samples::<i16>()
        .collect::<std::result::Result<_, _>>()?)
}

fn wav_spec(sample_rate: u32) -> hound::WavSpec {
    hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    }
}

mod endpoint {
    use std::collections::VecDeque;

    use super::MIC_RATE;

    const PREROLL: usize = MIC_RATE as usize / 10;
    const ONSET: usize = MIC_RATE as usize * 60 / 1_000;
    const MIN_VOICED: usize = MIC_RATE as usize * 170 / 1_000;
    const SILENCE: usize = MIC_RATE as usize * 650 / 1_000;
    const MAX_TURN: usize = MIC_RATE as usize * 15;

    pub enum Event {
        None,
        Start,
        End(Vec<i16>),
    }

    #[derive(Default)]
    pub struct Endpoint {
        preroll: VecDeque<i16>,
        capture: Vec<i16>,
        voiced: usize,
        silence: usize,
    }

    impl Endpoint {
        pub fn push(&mut self, frame: &[i16]) -> Event {
            if frame.is_empty() {
                return Event::None;
            }
            let sum = frame
                .iter()
                .map(|&sample| f64::from(sample).powi(2))
                .sum::<f64>();
            let voiced = sum / frame.len() as f64 >= (32768.0_f64 * 0.02).powi(2);
            if self.capture.is_empty() {
                self.preroll.extend(frame);
                self.preroll
                    .drain(..self.preroll.len().saturating_sub(PREROLL));
                self.voiced = if voiced { self.voiced + frame.len() } else { 0 };
                if self.voiced >= ONSET {
                    self.capture.extend(self.preroll.drain(..));
                    return Event::Start;
                }
            } else {
                self.capture.extend_from_slice(frame);
                if voiced {
                    self.voiced += frame.len();
                    self.silence = 0;
                } else {
                    self.silence += frame.len();
                }
                if self.silence >= SILENCE || self.capture.len() >= MAX_TURN {
                    let pcm = std::mem::take(&mut self.capture);
                    let valid = self.voiced >= MIN_VOICED;
                    self.voiced = 0;
                    self.silence = 0;
                    if valid {
                        return Event::End(pcm);
                    }
                }
            }
            Event::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::endpoint::{Endpoint, Event};

    #[test]
    fn completes_after_speech_and_trailing_silence() {
        let mut endpoint = Endpoint::default();
        let voice = [1800; 160];
        let silence = [0; 160];
        for _ in 0..5 {
            assert!(matches!(endpoint.push(&voice), Event::None));
        }
        assert!(matches!(endpoint.push(&voice), Event::Start));
        for _ in 0..20 {
            assert!(matches!(endpoint.push(&voice), Event::None));
        }
        for _ in 0..64 {
            assert!(matches!(endpoint.push(&silence), Event::None));
        }
        assert!(matches!(endpoint.push(&silence), Event::End(_)));
    }

    #[test]
    fn short_noise_can_interrupt_but_does_not_dispatch_a_turn() {
        let mut endpoint = Endpoint::default();
        for _ in 0..5 {
            assert!(matches!(endpoint.push(&[1800; 160]), Event::None));
        }
        assert!(matches!(endpoint.push(&[1800; 160]), Event::Start));
        for _ in 0..65 {
            assert!(matches!(endpoint.push(&[0; 160]), Event::None));
        }
    }
}
