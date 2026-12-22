#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod codec;

pub use codec::{Error, decode, decoded_capacity, encode, encoded_len};

use bainova_ffi::guard_or;
use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum BainovaBase64Status {
    Ok = 0,
    Length = 1,
    Padding = 2,
    AfterPadding = 3,
    Character = 4,
    NonCanonical = 5,
    TooLong = 6,
    Internal = 7,
}

fn status(error: Error) -> BainovaBase64Status {
    match error {
        Error::Length => BainovaBase64Status::Length,
        Error::Padding => BainovaBase64Status::Padding,
        Error::AfterPadding => BainovaBase64Status::AfterPadding,
        Error::Character => BainovaBase64Status::Character,
        Error::NonCanonical => BainovaBase64Status::NonCanonical,
        Error::TooLong => BainovaBase64Status::TooLong,
    }
}

/// Encodes `len` bytes into `out_len` characters, which must be
/// `ceil(len / 3) * 4`.
///
/// # Safety
/// `bytes` points to `len` readable bytes, or `len` is 0. `out` points to
/// `out_len` writable bytes that do not overlap them, or `out_len` is 0.
/// The output can be uninitialized. On success, every output byte is written.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_base64_encode(
    bytes: *const u8,
    len: usize,
    out: *mut u8,
    out_len: usize,
) -> BainovaBase64Status {
    guard_or(BainovaBase64Status::Internal, || {
        if codec::encoded_len(len) != Some(out_len) {
            return None;
        }
        // SAFETY: the caller guarantees `len` readable bytes.
        let bytes = unsafe { bainova_ffi::input(bytes, len) }?;
        // SAFETY: the caller guarantees writable bytes apart from `bytes`.
        // MaybeUninit<u8> has the same layout and accepts uninitialized bytes.
        let out = unsafe { bainova_ffi::output(out.cast::<MaybeUninit<u8>>(), out_len) }?;
        codec::encode_uninit(bytes, out);
        Some(BainovaBase64Status::Ok)
    })
}

/// Decodes `len` characters into `out`, which holds at least `len / 4 * 3`
/// bytes, and stores the decoded length in `*written` (0 on an error).
///
/// # Safety
/// `text` points to `len` readable bytes, or `len` is 0. `out` points to
/// `out_len` writable bytes that do not overlap them, or `out_len` is 0.
/// `written` points to a writable value.
/// The output may be uninitialized. On success, the first `*written` bytes
/// are initialized.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_base64_decode(
    text: *const u8,
    len: usize,
    canonical: bool,
    max_decoded: usize,
    out: *mut u8,
    out_len: usize,
    written: *mut usize,
) -> BainovaBase64Status {
    guard_or(BainovaBase64Status::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let written = unsafe { written.as_mut() }?;
        *written = 0;
        if out_len < codec::decoded_capacity(len) {
            return None;
        }
        // SAFETY: the caller guarantees `len` readable bytes.
        let text = unsafe { bainova_ffi::input(text, len) }?;
        // SAFETY: the caller guarantees writable bytes apart from `text`.
        // MaybeUninit<u8> has the same layout and accepts uninitialized bytes.
        let out = unsafe { bainova_ffi::output(out.cast::<MaybeUninit<u8>>(), out_len) }?;
        Some(match codec::decode_uninit(text, canonical, max_decoded, out) {
            Ok(len) => {
                *written = len;
                BainovaBase64Status::Ok
            }
            Err(error) => status(error),
        })
    })
}
