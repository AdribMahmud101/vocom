//! Minimal little-endian PCM16 WAV codec used at the subprocess boundary.

use vocom_core::{Result, VocomError};

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PcmWave {
    pub samples: Vec<i16>,
    pub rate: u32,
}

/// Build a canonical mono PCM16 WAV entirely in memory.
pub(crate) fn encode_wav(pcm: &[i16], rate: u32) -> Result<Vec<u8>> {
    if rate == 0 {
        return Err(VocomError::Config("WAV sample rate must be nonzero".into()));
    }
    if rate > u32::MAX / 2 {
        return Err(VocomError::Config(
            "WAV sample rate is too large for PCM16 byte rate".into(),
        ));
    }
    let data_len = pcm
        .len()
        .checked_mul(2)
        .and_then(|len| u32::try_from(len).ok())
        .ok_or_else(|| VocomError::Config("PCM is too large for a WAV file".into()))?;
    let total_len = data_len
        .checked_add(36)
        .ok_or_else(|| VocomError::Config("PCM is too large for a WAV file".into()))?;

    let mut wav = vec![0_u8; total_len as usize + 8];
    wav[0..4].copy_from_slice(b"RIFF");
    put_u32(&mut wav, 4, total_len);
    wav[8..12].copy_from_slice(b"WAVE");
    wav[12..16].copy_from_slice(b"fmt ");
    put_u32(&mut wav, 16, 16); // PCM fmt chunk size
    put_u16(&mut wav, 20, 1); // WAVE_FORMAT_PCM
    put_u16(&mut wav, 22, 1); // mono
    put_u32(&mut wav, 24, rate);
    put_u32(&mut wav, 28, rate * 2); // byte rate
    put_u16(&mut wav, 32, 2); // block align
    put_u16(&mut wav, 34, 16); // bits per sample
    wav[36..40].copy_from_slice(b"data");
    put_u32(&mut wav, 40, data_len);
    for (sample, bytes) in pcm.iter().zip(wav[44..].chunks_exact_mut(2)) {
        bytes.copy_from_slice(&sample.to_le_bytes());
    }
    Ok(wav)
}

/// Decode the mono PCM16 WAV emitted by `vocom-tts`.
pub(crate) fn decode_wav(wav: &[u8]) -> Result<PcmWave> {
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(invalid("missing RIFF/WAVE header"));
    }

    let mut format = None;
    let mut data = None;
    let mut offset = 12_usize;
    while offset.saturating_add(8) <= wav.len() {
        let id = &wav[offset..offset + 4];
        let size = get_u32(wav, offset + 4)? as usize;
        let start = offset + 8;
        let end = start
            .checked_add(size)
            .ok_or_else(|| invalid("WAV chunk size overflow"))?;
        if end > wav.len() {
            return Err(invalid("truncated WAV chunk"));
        }
        match id {
            b"fmt " if format.is_none() => format = Some(&wav[start..end]),
            b"data" if data.is_none() => data = Some(&wav[start..end]),
            _ => {}
        }
        offset = end
            .checked_add(size & 1)
            .ok_or_else(|| invalid("WAV chunk padding overflow"))?;
    }

    let format = format.ok_or_else(|| invalid("missing fmt chunk"))?;
    if format.len() < 16 {
        return Err(invalid("truncated fmt chunk"));
    }
    if get_u16(format, 0)? != 1 {
        return Err(invalid("expected WAVE_FORMAT_PCM"));
    }
    if get_u16(format, 2)? != 1 || get_u16(format, 14)? != 16 {
        return Err(invalid("expected mono 16-bit PCM"));
    }
    let rate = get_u32(format, 4)?;
    if rate == 0 {
        return Err(invalid("zero WAV sample rate"));
    }
    let data = data.ok_or_else(|| invalid("missing data chunk"))?;
    if data.len() % 2 != 0 {
        return Err(invalid("odd PCM data length"));
    }
    let samples = data
        .chunks_exact(2)
        .map(|bytes| i16::from_le_bytes([bytes[0], bytes[1]]))
        .collect();
    Ok(PcmWave { samples, rate })
}

fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u16(bytes: &[u8], offset: usize) -> Result<u16> {
    let raw = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| invalid("truncated WAV integer"))?;
    Ok(u16::from_le_bytes([raw[0], raw[1]]))
}

fn get_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let raw = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| invalid("truncated WAV integer"))?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

fn invalid(message: &str) -> VocomError {
    VocomError::Engine(format!("invalid WAV: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm16_wav_round_trips_and_has_the_expected_header() {
        let pcm = [0, 1, -1, 12_345, -12_345];
        let bytes = encode_wav(&pcm, 44_100).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(get_u32(&bytes, 24).unwrap(), 44_100);
        assert_eq!(get_u16(&bytes, 22).unwrap(), 1);
        assert_eq!(get_u16(&bytes, 34).unwrap(), 16);
        assert_eq!(get_u32(&bytes, 40).unwrap() as usize, pcm.len() * 2);
        assert_eq!(
            decode_wav(&bytes).unwrap(),
            PcmWave {
                samples: pcm.to_vec(),
                rate: 44_100,
            }
        );
    }

    #[test]
    fn decoder_rejects_truncated_and_non_mono_audio() {
        let bytes = encode_wav(&[1, 2], 16_000).unwrap();
        assert!(decode_wav(&bytes[..bytes.len() - 1]).is_err());

        let mut stereo = bytes.clone();
        put_u16(&mut stereo, 22, 2);
        assert!(decode_wav(&stereo).is_err());
    }
}
