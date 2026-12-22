//! The Hugging Face exports: what C++ model sources resolve through
//! (`ModelSourceHub`), and the download `bainova model install` runs, which
//! tests/ext/extension_manager drives over local fixtures.

use super::host::Callbacks;
use super::types::*;
use super::{BainovaExtensionSink, report};
use crate::error::{Error, Result};
use crate::fs;
use crate::host::Item;
use crate::transfer::download::{self, Options};
use crate::transfer::hub;
use bainova_ffi::guard;
use std::ffi::c_void;
use std::path::PathBuf;

/// Sends `bytes` to `sink`, which may be null only for empty bytes.
///
/// # Safety
/// `sink` may be called with `context` for the call.
unsafe fn send(sink: BainovaExtensionSink, context: *mut c_void, bytes: &[u8]) -> BainovaExtensionStatus {
    match sink {
        Some(sink) => {
            // SAFETY: as the caller guarantees; `bytes` outlives the call.
            unsafe { sink(context, BainovaExtensionBytes::new(bytes).data, bytes.len()) };
            BainovaExtensionStatus::Ok
        }
        None => BainovaExtensionStatus::Internal,
    }
}

/// The user cache directory of a configuration.
///
/// # Safety
/// `config` is null or valid with readable byte ranges.
unsafe fn user_cache(config: *const BainovaExtensionConfig) -> Option<Option<PathBuf>> {
    // SAFETY: as the caller guarantees.
    let config = unsafe { config.as_ref() }?;
    // SAFETY: as the caller guarantees.
    Some(unsafe { config.decode() }?.user_cache_directory)
}

/// The body of a GET of a Hub `url`, at most `limit` bytes, to `body`;
/// REJECTED with the error text to `message`. See
/// include/bainova/extension_manager.h.
///
/// # Safety
/// `config` points to a valid value whose byte ranges are readable; `url`
/// names readable bytes; `body` and `message` may be called with `context`
/// for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_model_hub_get(
    config: *const BainovaExtensionConfig,
    url: BainovaExtensionBytes,
    limit: u64,
    body: BainovaExtensionSink,
    message: BainovaExtensionSink,
    context: *mut c_void,
) -> BainovaExtensionStatus {
    guard(BainovaExtensionStatus::Internal, || {
        // SAFETY: as the caller guarantees.
        let (Some(cache), Some(url)) = (unsafe { user_cache(config) }, unsafe { url.get() }) else {
            return BainovaExtensionStatus::Internal;
        };
        if body.is_none() || message.is_none() {
            return BainovaExtensionStatus::Internal;
        }
        match hub::get(url, limit, cache.as_deref()) {
            // SAFETY: the caller allows calling `body` with `context`.
            Ok(text) => unsafe { send(body, context, &text) },
            // SAFETY: the caller allows calling `message` with `context`.
            Err(error) => unsafe { report(error, message, context) },
        }
    })
}

/// HF_ENDPOINT, else https://huggingface.co, without trailing slashes, to
/// `sink`.
///
/// # Safety
/// `sink` may be called with `context` for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_model_hub_endpoint(
    sink: BainovaExtensionSink,
    context: *mut c_void,
) -> BainovaExtensionStatus {
    // SAFETY: the caller allows calling `sink` with `context`.
    guard(BainovaExtensionStatus::Internal, || unsafe { send(sink, context, &hub::endpoint()) })
}

/// `path` with each byte but RFC 3986 unreserved ones and `/` as `%XX`, to
/// `sink`.
///
/// # Safety
/// `path` names readable bytes; `sink` may be called with `context` for the
/// call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_model_hub_escape(
    path: BainovaExtensionBytes,
    sink: BainovaExtensionSink,
    context: *mut c_void,
) -> BainovaExtensionStatus {
    guard(BainovaExtensionStatus::Internal, || {
        // SAFETY: as the caller guarantees.
        let Some(path) = (unsafe { path.get() }) else {
            return BainovaExtensionStatus::Internal;
        };
        // SAFETY: the caller allows calling `sink` with `context`.
        unsafe { send(sink, context, &hub::escape(path)) }
    })
}

/// The items as the download takes them; `None` for a broken range.
///
/// # Safety
/// `items` points to `count` values with readable byte ranges, or `count`
/// is 0.
unsafe fn items(items: *const BainovaModelItem, count: usize) -> Option<Vec<Item>> {
    // SAFETY: as the caller guarantees.
    let items = unsafe { bainova_ffi::input(items, count) }?;
    // SAFETY: as the caller guarantees for each range.
    let text = |bytes: BainovaExtensionBytes| String::from_utf8(unsafe { bytes.get() }?.to_vec()).ok();
    items
        .iter()
        .map(|item| {
            Some(Item {
                repo: text(item.repo)?,
                revision: text(item.revision)?,
                path: text(item.path)?,
                size: item.size,
                sha256: text(item.sha256)?,
            })
        })
        .collect()
}

/// Brings every item into `<store>/blobs/<sha256>` over `connections`
/// connections in `chunk_bytes` ranges, as `bainova model install` does; the
/// host's `write`, `available_space` and `clone_file` are called.
///
/// # Safety
/// `items` points to `count` values with readable byte ranges, or `count`
/// is 0; `store` names readable bytes; `config` and `host` as for
/// `bainova_model_hub_get`, with the host's callbacks callable until this
/// returns; `message` may be called with `context` for the call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bainova_model_fetch(
    items_in: *const BainovaModelItem,
    count: usize,
    store: BainovaExtensionBytes,
    connections: u32,
    chunk_bytes: u64,
    config: *const BainovaExtensionConfig,
    host: *const BainovaExtensionHost,
    message: BainovaExtensionSink,
    context: *mut c_void,
) -> BainovaExtensionStatus {
    guard(BainovaExtensionStatus::Internal, || {
        // SAFETY: as the caller guarantees.
        let decoded =
            unsafe { (items(items_in, count), store.get(), user_cache(config), host.as_ref()) };
        let (Some(list), Some(store), Some(cache), Some(table)) = decoded else {
            return BainovaExtensionStatus::Internal;
        };
        if chunk_bytes == 0 {
            return BainovaExtensionStatus::Internal;
        }
        let mut callbacks = Callbacks::new(table, cache.clone());
        let options = Options { connections: connections as usize, chunk_bytes };
        let result: Result<()> =
            download::fetch(&mut callbacks, &list, &fs::path(store), options, cache.as_deref());
        match result {
            Ok(()) => BainovaExtensionStatus::Ok,
            Err(Error::Stopped) => BainovaExtensionStatus::Stopped,
            // SAFETY: the caller allows calling `message` with `context`.
            Err(error) => unsafe { report(error, message, context) },
        }
    })
}
