#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod decode;
mod encode;
mod rgba;

use std::ffi::c_void;

use bainova_ffi::{guard, guard_or};

use decode::{Error, Format};

/// `BAINOVA_PNG_RGB8` and `BAINOVA_PNG_RGBA8`.
const FORMAT_RGB8: u32 = 0;
const FORMAT_RGBA8: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum BainovaPngStatus {
    Ok = 0,
    Invalid = 1,
    Internal = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BainovaPngDimensions {
    pub width: u32,
    pub height: u32,
}

fn status(result: Result<(), Error>) -> BainovaPngStatus {
    match result {
        Ok(()) => BainovaPngStatus::Ok,
        Err(Error::Invalid) => BainovaPngStatus::Invalid,
        Err(Error::Internal) => BainovaPngStatus::Internal,
    }
}

/// Opaque to C. Holds a PNG opened by `bainova_png_open` until it is decoded.
pub struct BainovaPngDecoder {
    png: Option<decode::Png<'static>>,
}

/// Receives the encoded PNG, borrowed for the call.
pub type BainovaPngBytesFn = unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize);

/// # Safety
/// `bytes` points to `len` readable bytes, or `len` is 0, and they stay
/// readable and unchanged until the decoder stored in `decoder` is closed.
/// `decoder` and `out` point to writable values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_png_open(
    bytes: *const u8,
    len: usize,
    format: u32,
    decoder: *mut *mut BainovaPngDecoder,
    out: *mut BainovaPngDimensions,
) -> BainovaPngStatus {
    guard_or(BainovaPngStatus::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects nulls.
        let (Some(decoder), Some(out)) = (unsafe { decoder.as_mut() }, unsafe { out.as_mut() })
        else {
            return None;
        };
        *decoder = std::ptr::null_mut();
        // SAFETY: the caller keeps the bytes readable and unchanged until the
        // decoder that borrows them is closed, so `'static` never outlives them.
        let bytes = unsafe { bainova_ffi::input(bytes, len) }?;
        let format = match format {
            FORMAT_RGB8 => Format::Rgb8,
            FORMAT_RGBA8 => Format::Rgba8,
            _ => return None,
        };
        Some(status(decode::open(bytes, format).map(|png| {
            let (width, height) = png.size();
            *out = BainovaPngDimensions { width, height };
            *decoder = Box::into_raw(Box::new(BainovaPngDecoder { png: Some(png) }));
        })))
    })
}

/// # Safety
/// `decoder` comes from `bainova_png_open` and is not closed. `pixels` points to
/// `len` writable bytes, or `len` is 0, and does not overlap the PNG bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_png_decode(
    decoder: *mut BainovaPngDecoder,
    pixels: *mut u8,
    len: usize,
) -> BainovaPngStatus {
    guard_or(BainovaPngStatus::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let decoder = unsafe { decoder.as_mut() }?;
        // A decoder decodes once.
        let png = decoder.png.take()?;
        // SAFETY: the caller supplies an exclusive writable output buffer.
        let pixels = unsafe { bainova_ffi::output(pixels, len) }?;
        Some(status(png.decode(pixels)))
    })
}

bainova_ffi::export_free! {
    /// Frees a handle; null is a no-op.
    /// `handle` comes from `bainova_png_open`.
    bainova_png_close(BainovaPngDecoder)
}

/// # Safety
/// `rgba` points to `len` readable bytes, or `len` is 0. `bytes` reads the
/// encoded PNG only during the call and does not unwind.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_png_encode_rgba8(
    rgba: *const u8,
    len: usize,
    width: u32,
    height: u32,
    bytes: Option<BainovaPngBytesFn>,
    context: *mut c_void,
) -> BainovaPngStatus {
    guard(BainovaPngStatus::Internal, || {
        // SAFETY: the caller supplies `len` readable bytes.
        let (Some(rgba), Some(bytes)) = (unsafe { bainova_ffi::input(rgba, len) }, bytes) else {
            return BainovaPngStatus::Internal;
        };
        let png = match encode::encode_rgba8(rgba, width, height) {
            Ok(png) => png,
            Err(error) => return status(Err(error)),
        };
        // SAFETY: `png` outlives the call, and the callback follows the
        // contract above.
        unsafe { bytes(context, png.as_ptr(), png.len()) };
        BainovaPngStatus::Ok
    })
}
