//! `bainova_extension_store_read`: the store directory and installed.json for
//! modules.cpp and catalog.cpp.

use super::types::*;
use super::{BainovaExtensionSink, report};
use crate::error::{Error, Result};
use crate::fs;
use crate::store;
use bainova_ffi::guard;
use std::ffi::{c_int, c_void};

type Directory = unsafe extern "C" fn(*mut c_void, BainovaExtensionBytes) -> c_int;
type Entry = unsafe extern "C" fn(*mut c_void, *const BainovaExtensionInstalled) -> c_int;

/// # Safety
/// As for `bainova_extension_store_read`.
unsafe fn read(
    config: &BainovaExtensionConfig,
    directory: Directory,
    entry: Entry,
    context: *mut c_void,
) -> Result<()> {
    // SAFETY: the caller guarantees the configuration's byte ranges.
    let config = unsafe { config.decode() }.ok_or(Error::Internal)?;
    let path = store::directory(&config)?;
    // SAFETY: the caller allows calling `directory` with `context`; the
    // bytes outlive the call.
    if unsafe { directory(context, BainovaExtensionBytes::new(fs::bytes(&path))) } != 0 {
        return Err(Error::Stopped);
    }
    for installed in store::read(&path)? {
        let view = BainovaExtensionInstalled {
            name: BainovaExtensionBytes::new(installed.name.as_bytes()),
            version: BainovaExtensionBytes::new(installed.version.as_bytes()),
            kind: BainovaExtensionBytes::new(installed.source.kind.as_bytes()),
            location: BainovaExtensionBytes::new(installed.source.location.as_bytes()),
            revision: BainovaExtensionBytes::new(installed.source.revision.as_bytes()),
            digest: BainovaExtensionBytes::new(installed.digest.as_bytes()),
            replace_builtin: u8::from(installed.replace_builtin),
        };
        // SAFETY: as for `directory`; `view` and its bytes outlive the call.
        if unsafe { entry(context, &view) } != 0 {
            return Err(Error::Stopped);
        }
    }
    Ok(())
}

/// Reports the store directory once, then each installed extension; a
/// failure's text goes to `message`. See include/bainova/extension_manager.h.
///
/// # Safety
/// `config` points to a valid value whose byte ranges are readable; the
/// callbacks may be called with `context` until this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_extension_store_read(
    config: *const BainovaExtensionConfig,
    directory: Option<Directory>,
    entry: Option<Entry>,
    message: BainovaExtensionSink,
    context: *mut c_void,
) -> BainovaExtensionStatus {
    guard(BainovaExtensionStatus::Internal, || {
        // SAFETY: the caller passes a valid value or null.
        let (Some(config), Some(directory), Some(entry), Some(_)) =
            (unsafe { config.as_ref() }, directory, entry, message)
        else {
            return BainovaExtensionStatus::Internal;
        };
        // SAFETY: as the caller guarantees.
        match unsafe { read(config, directory, entry, context) } {
            Ok(()) => BainovaExtensionStatus::Ok,
            // SAFETY: the caller allows calling `message` with `context`.
            Err(error) => unsafe { report(error, message, context) },
        }
    })
}
