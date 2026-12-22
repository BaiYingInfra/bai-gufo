//! The C interface of the writer, through which json_write_test compares it
//! with C++ `json::Value::dump` and `tojson`. Bainova itself does not call it.

use crate::value::{Limits, ValueError, parse_value};
use crate::write::{Numbers, Spacing, Style, write};
use crate::{BainovaJsonBytesFn, BainovaJsonParse};
use bainova_ffi::guard_or;
use std::ffi::c_void;

/// Writes tokens as parsed (`Numbers::AsParsed`) instead of canonically.
pub const BAINOVA_JSON_DUMP_AS_PARSED: u32 = 1;
/// Writes `, ` and `: ` (`tojson`) instead of `,` and `:` (`dump`).
pub const BAINOVA_JSON_DUMP_SPACED: u32 = 2;

/// Parses `data` as `bainova_json_parse` does into a value tree, and passes it
/// to `out` as written in the style `flags` selects. On `Rejected`, `error`
/// got the reason unless it is null.
///
/// # Safety
/// `data` points to `len` readable bytes that stay unchanged during the
/// call, or `len` is 0; each callback may be called with `context` until this
/// returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_json_dump(
    data: *const u8,
    len: usize,
    flags: u32,
    out: Option<BainovaJsonBytesFn>,
    error: Option<BainovaJsonBytesFn>,
    context: *mut c_void,
) -> BainovaJsonParse {
    guard_or(BainovaJsonParse::Internal, || {
        // SAFETY: the caller guarantees `len` readable bytes.
        let text = unsafe { bainova_ffi::input(data, len) }?;
        let out = out?;
        if flags & !(BAINOVA_JSON_DUMP_AS_PARSED | BAINOVA_JSON_DUMP_SPACED) != 0 {
            return None;
        }
        let style = Style {
            numbers: if flags & BAINOVA_JSON_DUMP_AS_PARSED != 0 {
                Numbers::AsParsed
            } else {
                Numbers::Canonical
            },
            spacing: if flags & BAINOVA_JSON_DUMP_SPACED != 0 {
                Spacing::Spaced
            } else {
                Spacing::Compact
            },
        };
        let value = match parse_value(text, Limits::NONE) {
            Ok(value) => value,
            Err(failure) => {
                if let (ValueError::Rejected(reason), Some(error)) = (failure, error) {
                    // SAFETY: the caller allows calling `error` with
                    // `context`; `reason` is static.
                    unsafe { error(context, reason.as_ptr(), reason.len()) };
                }
                return Some(status(failure));
            }
        };
        let mut written = String::new();
        if write(&value, style, &mut written).is_err() {
            return Some(BainovaJsonParse::NoMemory);
        }
        // SAFETY: the caller allows calling `out` with `context`; `written`
        // lives until it returns.
        unsafe { out(context, written.as_ptr(), written.len()) };
        Some(BainovaJsonParse::Complete)
    })
}

/// The status for a failed parse. No limits are set, so `TooLarge` is a bug
/// too.
fn status(failure: ValueError) -> BainovaJsonParse {
    match failure {
        ValueError::Rejected(_) => BainovaJsonParse::Rejected,
        ValueError::NoMemory => BainovaJsonParse::NoMemory,
        ValueError::TooLarge | ValueError::Internal => BainovaJsonParse::Internal,
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;

    unsafe extern "C" fn keep(context: *mut c_void, data: *const u8, len: usize) {
        // SAFETY: tests pass a live `Vec<u8>` and the writer readable bytes.
        unsafe {
            (*context.cast::<Vec<u8>>()).extend_from_slice(std::slice::from_raw_parts(data, len))
        };
    }

    fn run(text: &[u8], flags: u32) -> (BainovaJsonParse, String) {
        let mut seen = Vec::new();
        let context = std::ptr::from_mut(&mut seen).cast();
        // SAFETY: `text` and `seen` outlive the call.
        let status = unsafe {
            bainova_json_dump(text.as_ptr(), text.len(), flags, Some(keep), Some(keep), context)
        };
        (status, String::from_utf8(seen).unwrap())
    }

    #[test]
    fn failures_map_to_statuses() {
        assert_eq!(status(ValueError::Rejected("x")), BainovaJsonParse::Rejected);
        assert_eq!(status(ValueError::NoMemory), BainovaJsonParse::NoMemory);
        assert_eq!(status(ValueError::Internal), BainovaJsonParse::Internal);
        assert_eq!(status(ValueError::TooLarge), BainovaJsonParse::Internal);
    }

    #[test]
    fn styles_cross_the_boundary() {
        let text = br#"{"a": [1.0, 2]}"#;
        assert_eq!(run(text, 0), (BainovaJsonParse::Complete, r#"{"a":[1,2]}"#.into()));
        assert_eq!(
            run(text, BAINOVA_JSON_DUMP_AS_PARSED | BAINOVA_JSON_DUMP_SPACED),
            (BainovaJsonParse::Complete, r#"{"a": [1.0, 2]}"#.into())
        );
        assert_eq!(run(b"[1,]", 0), (BainovaJsonParse::Rejected, "bad number".into()));
        assert_eq!(run(b"1", 4).0, BainovaJsonParse::Internal);
        // SAFETY: the null pointer comes with a nonzero length, which the
        // function rejects before reading.
        let status = unsafe {
            bainova_json_dump(std::ptr::null(), 1, 0, Some(keep), None, std::ptr::null_mut())
        };
        assert_eq!(status, BainovaJsonParse::Internal);
    }
}
