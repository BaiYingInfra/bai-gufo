#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod decode;
mod orientation;

use bainova_ffi::guard_or;

use decode::Error;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum BainovaJpegStatus {
    Ok = 0,
    Invalid = 1,
    Internal = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BainovaJpegInfo {
    pub width: u32,
    pub height: u32,
    pub orientation: u32,
}

fn status(result: Result<(), Error>) -> BainovaJpegStatus {
    match result {
        Ok(()) => BainovaJpegStatus::Ok,
        Err(Error::Invalid) => BainovaJpegStatus::Invalid,
        Err(Error::Internal) => BainovaJpegStatus::Internal,
    }
}

/// Opaque to C. Holds a JPEG opened by `bainova_jpeg_open` until it is decoded.
pub struct BainovaJpegDecoder {
    jpeg: Option<decode::Jpeg<'static>>,
}

/// # Safety
/// `bytes` points to `len` readable bytes, or `len` is 0, and they stay
/// readable and unchanged until the decoder stored in `decoder` is closed.
/// `decoder` and `out` point to writable values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_jpeg_open(
    bytes: *const u8,
    len: usize,
    decoder: *mut *mut BainovaJpegDecoder,
    out: *mut BainovaJpegInfo,
) -> BainovaJpegStatus {
    guard_or(BainovaJpegStatus::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects nulls.
        let (Some(decoder), Some(out)) = (unsafe { decoder.as_mut() }, unsafe { out.as_mut() })
        else {
            return None;
        };
        *decoder = std::ptr::null_mut();
        // SAFETY: the caller keeps the bytes readable and unchanged until the
        // decoder that borrows them is closed, so `'static` never outlives them.
        let bytes = unsafe { bainova_ffi::input(bytes, len) }?;
        Some(status(decode::open(bytes).map(|jpeg| {
            let (width, height) = jpeg.size();
            *out = BainovaJpegInfo { width, height, orientation: orientation::of(bytes) };
            *decoder = Box::into_raw(Box::new(BainovaJpegDecoder { jpeg: Some(jpeg) }));
        })))
    })
}

/// # Safety
/// `decoder` comes from `bainova_jpeg_open` and is not closed. `rgb` points to
/// `rgb_len` writable bytes, or `rgb_len` is 0, and does not overlap the JPEG
/// bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_jpeg_decode_rgb8(
    decoder: *mut BainovaJpegDecoder,
    rgb: *mut u8,
    rgb_len: usize,
) -> BainovaJpegStatus {
    guard_or(BainovaJpegStatus::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let decoder = unsafe { decoder.as_mut() }?;
        // A decoder decodes once.
        let jpeg = decoder.jpeg.take()?;
        // SAFETY: the caller supplies an exclusive writable output buffer.
        let rgb = unsafe { bainova_ffi::output(rgb, rgb_len) }?;
        Some(status(jpeg.decode_rgb8(rgb)))
    })
}

bainova_ffi::export_free! {
    /// Frees a handle; null is a no-op.
    /// `handle` comes from `bainova_jpeg_open`.
    bainova_jpeg_close(BainovaJpegDecoder)
}
