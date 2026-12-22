#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod decode;
mod opus;
mod pcm;

use bainova_ffi::guard_or;
use std::ffi::{c_int, c_void};

use decode::{Error, Formats, Info, Limits};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum BainovaAudioStatus {
    Ok = 0,
    Unrecognized = 1,
    MalformedHeader = 2,
    UnsupportedCodec = 3,
    UnsupportedLayout = 4,
    OutOfBounds = 5,
    NoAudio = 6,
    TooLong = 7,
    Truncated = 8,
    NonFinite = 9,
    Stopped = 10,
    Internal = 11,
}

/// `BainovaAudioLimits::formats`: the strict WAV reader.
pub const BAINOVA_AUDIO_FORMATS_PCM_WAV: u32 = 0;
/// `BainovaAudioLimits::formats`: every container and codec symphonia decodes.
pub const BAINOVA_AUDIO_FORMATS_ALL: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BainovaAudioLimits {
    pub formats: u32,
    pub max_channels: u32,
    pub min_sample_rate: u32,
    pub max_sample_rate: u32,
    pub max_seconds: u64,
    pub max_pcm_bits: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BainovaAudioInfo {
    pub sample_rate: u32,
    pub channels: u32,
    pub frames: u64,
}

/// Returns nonzero to stop decoding.
pub type BainovaAudioStopFn = unsafe extern "C" fn(context: *mut c_void) -> c_int;
/// Takes the next interleaved samples, valid during the call only, of the
/// stream `info` describes; returns nonzero if it could not.
pub type BainovaAudioSinkFn = unsafe extern "C" fn(
    context: *mut c_void,
    info: *const BainovaAudioInfo,
    samples: *const f32,
    len: usize,
) -> c_int;

fn status(error: Error) -> BainovaAudioStatus {
    match error {
        Error::Unrecognized => BainovaAudioStatus::Unrecognized,
        Error::MalformedHeader => BainovaAudioStatus::MalformedHeader,
        Error::UnsupportedCodec => BainovaAudioStatus::UnsupportedCodec,
        Error::UnsupportedLayout => BainovaAudioStatus::UnsupportedLayout,
        Error::OutOfBounds => BainovaAudioStatus::OutOfBounds,
        Error::NoAudio => BainovaAudioStatus::NoAudio,
        Error::TooLong => BainovaAudioStatus::TooLong,
        Error::Truncated => BainovaAudioStatus::Truncated,
        Error::NonFinite => BainovaAudioStatus::NonFinite,
        Error::Stopped => BainovaAudioStatus::Stopped,
    }
}

fn c_info(info: &Info) -> BainovaAudioInfo {
    BainovaAudioInfo { sample_rate: info.sample_rate, channels: info.channels, frames: info.frames }
}

/// Decodes `bytes` and hands the interleaved samples to `sink` in order.
/// On an error, the samples already handed over are to be discarded.
///
/// # Safety
/// `bytes` points to `len` readable bytes, or `len` is 0. `limits` points to
/// a readable value. `stop`, if not null, and `sink` may be called with
/// `context` from this thread until this function returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_audio_decode(
    bytes: *const u8,
    len: usize,
    limits: *const BainovaAudioLimits,
    stop: Option<BainovaAudioStopFn>,
    sink: Option<BainovaAudioSinkFn>,
    context: *mut c_void,
) -> BainovaAudioStatus {
    guard_or(BainovaAudioStatus::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_ref` rejects null.
        let limits = unsafe { limits.as_ref() }?;
        let sink = sink?;
        // SAFETY: the caller guarantees `len` readable bytes.
        let bytes = unsafe { bainova_ffi::input(bytes, len) }?;
        let formats = match limits.formats {
            BAINOVA_AUDIO_FORMATS_PCM_WAV => Formats::PcmWav,
            BAINOVA_AUDIO_FORMATS_ALL => Formats::All,
            _ => return None,
        };
        let limits = Limits {
            formats,
            max_channels: limits.max_channels,
            min_sample_rate: limits.min_sample_rate,
            max_sample_rate: limits.max_sample_rate,
            max_seconds: limits.max_seconds,
            max_pcm_bits: limits.max_pcm_bits,
        };
        // SAFETY: the caller allows calling `stop` with `context` here.
        let mut stop = || stop.is_some_and(|stop| unsafe { stop(context) } != 0);
        let mut refused = false;
        let mut sink = |info: &Info, samples: &[f32]| {
            let info = c_info(info);
            // SAFETY: the caller allows calling `sink` with `context` here;
            // `info` and `samples` stay valid during the call.
            refused = unsafe { sink(context, &info, samples.as_ptr(), samples.len()) } != 0;
            !refused
        };
        Some(match decode::decode(bytes, &limits, &mut stop, &mut sink) {
            Ok(_) => BainovaAudioStatus::Ok,
            Err(_) if refused => BainovaAudioStatus::Internal,
            Err(error) => status(error),
        })
    })
}

/// Resamples `len` samples of one channel from `from_rate` to `to_rate` and
/// hands the result to `sink` in one call, with `frames` the output length.
/// Returns `OutOfBounds` when a rate is 0 or one rate exceeds
/// `bainova_resample::MAX_RATIO` times the other.
///
/// # Safety
/// `samples` points to `len` readable floats, or `len` is 0. `sink` may be
/// called with `context` from this thread until this function returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_audio_resample(
    samples: *const f32,
    len: usize,
    from_rate: u32,
    to_rate: u32,
    sink: Option<BainovaAudioSinkFn>,
    context: *mut c_void,
) -> BainovaAudioStatus {
    guard_or(BainovaAudioStatus::Internal, || {
        let sink = sink?;
        // SAFETY: the caller guarantees `len` readable floats.
        let samples = unsafe { bainova_ffi::input(samples, len) }?;
        let Ok(output) = bainova_resample::resample(samples, from_rate, to_rate) else {
            return Some(BainovaAudioStatus::OutOfBounds);
        };
        let info = BainovaAudioInfo { sample_rate: to_rate, channels: 1, frames: output.len() as u64 };
        // SAFETY: the caller allows calling `sink` with `context` here;
        // `info` and `output` stay valid during the call.
        Some(match unsafe { sink(context, &info, output.as_ptr(), output.len()) } {
            0 => BainovaAudioStatus::Ok,
            _ => BainovaAudioStatus::Internal,
        })
    })
}
