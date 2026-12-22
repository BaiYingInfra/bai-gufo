//! The `#[repr(C)]` mirrors of include/bainova/extension_manager.h.

use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BainovaExtensionStatus {
    Ok = 0,
    /// The message sink has the text.
    Rejected = 1,
    NoMemory = 2,
    /// A callback returned `HOST_STOPPED`.
    Stopped = 3,
    /// A null pointer or other caller bug, or a panic.
    Internal = 4,
}

pub const HOST_OK: c_int = 0;
/// A `std::exception`; `message` returns its `what()`.
pub const HOST_FAILED: c_int = 1;
/// The call stopped without a message.
pub const HOST_STOPPED: c_int = 2;
/// `ask`: standard input is not a terminal.
pub const HOST_NO_TERMINAL: c_int = 3;

pub use bainova_ffi::Text as BainovaExtensionBytes;

pub type Sink = unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize);
pub type BainovaExtensionSink = Option<Sink>;
pub type Each = unsafe extern "C" fn(
    context: *mut c_void,
    name: BainovaExtensionBytes,
    version: BainovaExtensionBytes,
) -> c_int;

#[repr(C)]
pub struct BainovaExtensionConfig {
    pub build_id: BainovaExtensionBytes,
    pub api_version: BainovaExtensionBytes,
    pub os_name: BainovaExtensionBytes,
    pub module_suffix: BainovaExtensionBytes,
    /// Empty when unknown.
    pub user_data_directory: BainovaExtensionBytes,
    pub builtin_models: BainovaExtensionBytes,
    /// Empty when unknown.
    pub user_cache_directory: BainovaExtensionBytes,
}

type Context = *mut c_void;
type Bytes = BainovaExtensionBytes;
/// A callback that answers through a sink.
pub type Query = unsafe extern "C" fn(Context, Bytes, BainovaExtensionSink, *mut c_void) -> c_int;
pub type Unary = unsafe extern "C" fn(Context, Bytes) -> c_int;
pub type Binary = unsafe extern "C" fn(Context, Bytes, Bytes) -> c_int;
/// A callback that reports pairs to `each`.
pub type Pairs = unsafe extern "C" fn(Context, Option<Each>, *mut c_void) -> c_int;

#[repr(C)]
pub struct BainovaExtensionHost {
    pub context: Context,
    pub message: Option<unsafe extern "C" fn(Context, BainovaExtensionSink, *mut c_void)>,
    pub write: Option<unsafe extern "C" fn(Context, c_int, Bytes) -> c_int>,
    pub ask: Option<Query>,
    pub set_env: Option<Binary>,
    pub canonical: Option<Query>,
    pub copy_source: Option<Binary>,
    pub lock_store: Option<Unary>,
    pub find_executable: Option<Query>,
    pub run: Option<
        unsafe extern "C" fn(
            Context,
            Bytes,
            *const Bytes,
            usize,
            *mut i32,
            BainovaExtensionSink,
            *mut c_void,
        ) -> c_int,
    >,
    pub module_build_id: Option<Query>,
    pub builtin_extensions: Option<Pairs>,
    pub check_conflicts_builtin: Option<Binary>,
    pub check_conflicts_installed: Option<Binary>,
    pub check_dependencies:
        Option<unsafe extern "C" fn(Context, Bytes, *const Bytes, usize, Bytes) -> c_int>,
    pub verify_module: Option<Unary>,
    pub clone_file: Option<unsafe extern "C" fn(Context, Bytes, Bytes, *mut u8) -> c_int>,
    pub model_sources: Option<Pairs>,
    pub resolve_model_source: Option<Query>,
    pub available_space: Option<unsafe extern "C" fn(Context, Bytes, *mut u64) -> c_int>,
}

#[repr(C)]
pub struct BainovaModelItem {
    pub repo: BainovaExtensionBytes,
    pub revision: BainovaExtensionBytes,
    pub path: BainovaExtensionBytes,
    pub sha256: BainovaExtensionBytes,
    pub size: u64,
}

#[repr(C)]
pub struct BainovaExtensionInstalled {
    pub name: BainovaExtensionBytes,
    pub version: BainovaExtensionBytes,
    pub kind: BainovaExtensionBytes,
    pub location: BainovaExtensionBytes,
    pub revision: BainovaExtensionBytes,
    pub digest: BainovaExtensionBytes,
    pub replace_builtin: u8,
}
