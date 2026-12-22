//! `model_run` and `model_resolve_arguments`: `bainova model` and the
//! `--model <id>` replacement `bainova-cli` runs before dispatching.

use super::host::Callbacks;
use super::run::{decode, run};
use super::types::*;
use crate::error::Error;
use crate::model;
use bainova_ffi::guard;

/// Runs `bainova model` with `args` (after `model`); as `extension_run`.
///
/// # Safety
/// As for `extension_run`.
pub unsafe fn model_run(
    args: &[&[u8]],
    config: *const BainovaExtensionConfig,
    host: *const BainovaExtensionHost,
) -> (BainovaExtensionStatus, i32) {
    // SAFETY: as the caller guarantees.
    unsafe { run(args, config, host, |h, c, a| model::run(h, c, a)) }
}

/// Calls `replace(index, path)` for each argument of the whole command line
/// `args` to replace with an installed model's path. `Rejected` comes with
/// the message of a known model that is not installed.
///
/// # Safety
/// As for `extension_run`.
pub unsafe fn model_resolve_arguments(
    args: &[&[u8]],
    config: *const BainovaExtensionConfig,
    host: *const BainovaExtensionHost,
    replace: &mut dyn FnMut(usize, &[u8]),
) -> (BainovaExtensionStatus, Vec<u8>) {
    guard((BainovaExtensionStatus::Internal, Vec::new()), || {
        // SAFETY: as the caller guarantees.
        let (config, table) = match unsafe { decode(args, config, host) } {
            Ok(decoded) => decoded,
            Err(status) => return (status, Vec::new()),
        };
        let mut report_one = |index: usize, path: &[u8]| {
            replace(index, path);
            Ok(())
        };
        let mut host = Callbacks::new(table, config.user_cache_directory.clone());
        match model::resolve_arguments(&mut host, &config, args, &mut report_one) {
            Ok(()) => (BainovaExtensionStatus::Ok, Vec::new()),
            Err(Error::Message(text)) => (BainovaExtensionStatus::Rejected, text),
            Err(Error::Stopped) => (BainovaExtensionStatus::Stopped, Vec::new()),
            Err(Error::NoMemory) => (BainovaExtensionStatus::NoMemory, Vec::new()),
            Err(Error::Internal) => (BainovaExtensionStatus::Internal, Vec::new()),
        }
    })
}
