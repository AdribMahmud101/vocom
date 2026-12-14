//! Publish a 16 kHz mono WAV as the microphone and wait for audible reply frames.
use std::{borrow::Cow, env, time::Duration};

use anyhow::{ensure, Context, Result};
use futures_util::StreamExt;
use livekit::{
    prelude::*,
    webrtc::{
        audio_frame::AudioFrame,
        audio_source::{native::NativeAudioSource, AudioSourceOptions, RtcAudioSource},
        audio_stream::native::NativeAudioStream,
    },
};

#[tokio::main]
async fn main() -> Result<()> {
    let path = env::args().nth(1).context("pass the input WAV path")?;
    let mut wav = hound::WavReader::open(path)?;
    let rate = 16_000;
    ensure!(
        wav.spec().sample_rate == rate && wav.spec().channels == 1,
        "expected 16 kHz mono WAV"
    );
    let samples = wav
        .samples::<i16>()
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let (room, mut events) = Room::connect(
        &env::var("LIVEKIT_URL")?,
        &env::var("LIVEKIT_TOKEN")?,
        RoomOptions::default(),
    )
    .await?;
    let source = NativeAudioSource::new(AudioSourceOptions::default(), rate, 1, 40);
    let mic =
        LocalAudioTrack::create_audio_track("recorded-mic", RtcAudioSource::Native(source.clone()));
    room.local_participant()
        .publish_track(
            LocalTrack::Audio(mic),
            TrackPublishOptions {
                source: TrackSource::Microphone,
                ..Default::default()
            },
        )
        .await?;

    let mut reply = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(event) = events.recv().await {
            if let RoomEvent::TrackSubscribed {
                track: RemoteTrack::Audio(track),
                ..
            } = event
            {
                return Some(NativeAudioStream::new(track.rtc_track(), rate as i32, 1));
            }
        }
        None
    })
    .await?
    .context("no Vocom reply track")?;

    let silence = vec![0; rate as usize];
    let send = async {
        for chunk in samples
            .iter()
            .chain(&silence)
            .copied()
            .collect::<Vec<_>>()
            .chunks(160)
        {
            source
                .capture_frame(&AudioFrame {
                    data: Cow::Borrowed(chunk),
                    sample_rate: rate,
                    num_channels: 1,
                    samples_per_channel: chunk.len() as u32,
                })
                .await?;
        }
        std::future::pending::<Result<()>>().await
    };
    let receive = async {
        let mut voiced = 0;
        while let Some(frame) = reply.next().await {
            voiced += frame
                .data
                .iter()
                .filter(|sample| sample.unsigned_abs() > 300)
                .count();
            if voiced >= 800 {
                return Ok(());
            }
        }
        anyhow::bail!("reply track ended before speech")
    };
    tokio::time::timeout(Duration::from_secs(40), async {
        tokio::select! {
            result = send => result,
            result = receive => result,
        }
    })
    .await??;
    println!("PASS: published recorded microphone and received audible reply samples");
    room.close().await?;
    Ok(())
}
