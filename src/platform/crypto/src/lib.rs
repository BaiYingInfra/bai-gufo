//! Cryptographic hashes for C++. `src/platform/crypto/sha256.hpp` wraps the C
//! interface in `include/bainova/crypto.h`.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod sha256;

use bainova_ffi::{guard, guard_or};
use std::ffi::c_int;

/// The opaque C handle of an incremental SHA-256.
pub struct BainovaSha256(sha256::Sha256);

const OK: c_int = 0;
const FAILED: c_int = 1;

fn boxed(state: sha256::Sha256) -> *mut BainovaSha256 {
    Box::into_raw(Box::new(BainovaSha256(state)))
}

/// Returns a new state, or null on failure.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn bainova_sha256_new() -> *mut BainovaSha256 {
    guard(std::ptr::null_mut(), || boxed(sha256::Sha256::new()))
}

/// Returns a copy of a state, or null on failure. A copy of a finished state
/// is finished, as an OpenSSL `EVP_MD_CTX_copy_ex` copy is.
///
/// # Safety
/// `state` is null or comes from `bainova_sha256_new` or `bainova_sha256_clone`
/// and is not freed, and no other call uses it concurrently.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_sha256_clone(state: *const BainovaSha256) -> *mut BainovaSha256 {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller upholds the contract above; `as_ref` rejects null.
        let state = unsafe { state.as_ref() }?;
        Some(boxed(state.0.clone()))
    })
}

/// Hashes `len` bytes. Returns 0, or 1 when the state is null or finished.
///
/// # Safety
/// `state` is null or a live state that no other call uses concurrently.
/// `bytes` points to `len` readable bytes, or `len` is 0.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_sha256_update(
    state: *mut BainovaSha256,
    bytes: *const u8,
    len: usize,
) -> c_int {
    guard_or(FAILED, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let state = unsafe { state.as_mut() }?;
        // SAFETY: the caller guarantees `len` readable bytes.
        let bytes = unsafe { bainova_ffi::input(bytes, len) }?;
        Some(match state.0.update(bytes) {
            Ok(()) => OK,
            Err(sha256::Finished) => FAILED,
        })
    })
}

/// Writes the 32-byte digest to `out` and finishes the state, which can then
/// only be cloned or freed. Returns 0, or 1 when the state is null or finished.
///
/// # Safety
/// `state` is null or a live state that no other call uses concurrently.
/// `out` points to 32 writable bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_sha256_finish(state: *mut BainovaSha256, out: *mut u8) -> c_int {
    guard_or(FAILED, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let state = unsafe { state.as_mut() }?;
        // SAFETY: the caller guarantees 32 exclusively writable bytes.
        let out = unsafe { bainova_ffi::output(out, 32) }?;
        Some(match state.0.finish() {
            Ok(digest) => {
                out.copy_from_slice(&digest);
                OK
            }
            Err(sha256::Finished) => FAILED,
        })
    })
}

bainova_ffi::export_free! {
    /// Frees a handle; null is a no-op.
    /// `handle` comes from `bainova_sha256_new` or `bainova_sha256_clone`.
    bainova_sha256_free(BainovaSha256)
}

#[cfg(test)]
#[allow(unsafe_code)]
mod abi_tests {
    use super::*;

    fn hex(digest: &[u8; 32]) -> String {
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn null_state_and_null_empty_input() {
        let mut out = [0u8; 32];
        // SAFETY: null is explicitly supported; the state lives until freed.
        unsafe {
            assert!(bainova_sha256_clone(std::ptr::null()).is_null());
            assert_eq!(bainova_sha256_update(std::ptr::null_mut(), b"a".as_ptr(), 1), FAILED);
            assert_eq!(bainova_sha256_finish(std::ptr::null_mut(), out.as_mut_ptr()), FAILED);
            bainova_sha256_free(std::ptr::null_mut());

            let state = bainova_sha256_new();
            assert!(!state.is_null());
            assert_eq!(bainova_sha256_update(state, std::ptr::null(), 0), OK);
            assert_eq!(bainova_sha256_update(state, std::ptr::null(), 1), FAILED);
            assert_eq!(bainova_sha256_finish(state, std::ptr::null_mut()), FAILED);
            assert_eq!(bainova_sha256_update(state, b"abc".as_ptr(), 3), OK);
            assert_eq!(bainova_sha256_finish(state, out.as_mut_ptr()), OK);
            bainova_sha256_free(state);
        }
        assert_eq!(hex(&out), ABC);
    }

    #[test]
    fn finished_state_rejects_update_and_finish() {
        let mut out = [0u8; 32];
        // SAFETY: the state lives until it is freed at the end.
        unsafe {
            let state = bainova_sha256_new();
            assert_eq!(bainova_sha256_update(state, b"abc".as_ptr(), 3), OK);
            assert_eq!(bainova_sha256_finish(state, out.as_mut_ptr()), OK);
            assert_eq!(hex(&out), ABC);
            let mut again = [7u8; 32];
            assert_eq!(bainova_sha256_update(state, b"a".as_ptr(), 1), FAILED);
            assert_eq!(bainova_sha256_finish(state, again.as_mut_ptr()), FAILED);
            assert_eq!(again, [7u8; 32]);
            let copy = bainova_sha256_clone(state);
            assert!(!copy.is_null());
            assert_eq!(bainova_sha256_finish(copy, again.as_mut_ptr()), FAILED);
            assert_eq!(again, [7u8; 32]);
            bainova_sha256_free(copy);
            bainova_sha256_free(state);
        }
    }

    #[test]
    fn clone_continues_independently() {
        let (mut prefix, mut full) = ([0u8; 32], [0u8; 32]);
        // SAFETY: both states live until they are freed at the end.
        unsafe {
            let state = bainova_sha256_new();
            assert_eq!(bainova_sha256_update(state, b"ab".as_ptr(), 2), OK);
            let copy = bainova_sha256_clone(state);
            assert!(!copy.is_null());
            assert_eq!(bainova_sha256_update(state, b"c".as_ptr(), 1), OK);
            assert_eq!(bainova_sha256_finish(copy, prefix.as_mut_ptr()), OK);
            assert_eq!(bainova_sha256_finish(state, full.as_mut_ptr()), OK);
            bainova_sha256_free(copy);
            bainova_sha256_free(state);
        }
        assert_eq!(
            hex(&prefix),
            "fb8e20fc2e4c3f248c60c39bd652f3c1347298bb977b8b4d5903b85055620603"
        );
        assert_eq!(hex(&full), ABC);
    }
}
