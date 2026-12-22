//! The entry points through a C host table: null handling, panics, statuses
//! and early stops. tests/ext/extension_manager/http_client_golden.py drives
//! the Hugging Face exports from C++.

use super::types::*;
use super::*;
use crate::host::env;
use std::ffi::{c_int, c_void};
use std::ptr;

/// What the test callbacks see and answer.
#[derive(Default)]
struct State {
    out: Vec<u8>,
    err: Vec<u8>,
    /// `write` answers this.
    write_status: c_int,
    message: Vec<u8>,
    directories: Vec<Vec<u8>>,
    entries: Vec<Vec<u8>>,
    /// The `replace` calls of `model_resolve_arguments`.
    replaced: Vec<(usize, Vec<u8>)>,
    /// `entry` answers this.
    stop: c_int,
}

fn state(context: *mut c_void) -> &'static mut State {
    // SAFETY: every test passes a live `State` as the context.
    unsafe { &mut *context.cast::<State>() }
}

fn view(bytes: BainovaExtensionBytes) -> Vec<u8> {
    // SAFETY: the crate passes readable ranges for the call.
    unsafe { bainova_ffi::input(bytes.data, bytes.len) }.unwrap().to_vec()
}

unsafe extern "C" fn message(
    context: *mut c_void,
    sink: BainovaExtensionSink,
    sink_context: *mut c_void,
) {
    let text = state(context).message.clone();
    // SAFETY: the crate passes a sink valid for the call.
    unsafe { sink.unwrap()(sink_context, text.as_ptr(), text.len()) };
}

unsafe extern "C" fn write(context: *mut c_void, stream: c_int, text: BainovaExtensionBytes) -> c_int {
    let state = state(context);
    let out = if stream == 1 { &mut state.out } else { &mut state.err };
    out.extend(view(text));
    state.write_status
}

unsafe extern "C" fn builtins(
    _context: *mut c_void,
    each: Option<Each>,
    each_context: *mut c_void,
) -> c_int {
    for name in [&b"zeta"[..], b"alpha"] {
        // SAFETY: the crate passes a callback valid for the call.
        if unsafe {
            each.unwrap()(
                each_context,
                BainovaExtensionBytes::new(name),
                BainovaExtensionBytes::new(b"1.0.0"),
            )
        } != 0
        {
            break;
        }
    }
    HOST_OK
}

unsafe extern "C" fn directory(context: *mut c_void, path: BainovaExtensionBytes) -> c_int {
    state(context).directories.push(view(path));
    0
}

unsafe extern "C" fn entry(
    context: *mut c_void,
    installed: *const BainovaExtensionInstalled,
) -> c_int {
    // SAFETY: the crate passes a valid entry for the call.
    let installed = unsafe { &*installed };
    let state = state(context);
    state.entries.push(view(installed.name));
    state.stop
}

unsafe extern "C" fn sink(context: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: the crate passes `len` readable bytes.
    let bytes = unsafe { bainova_ffi::input(data, len) }.unwrap();
    state(context).message = bytes.to_vec();
}

fn table(state: &mut State) -> BainovaExtensionHost {
    BainovaExtensionHost {
        context: (state as *mut State).cast(),
        message: Some(message),
        write: Some(write),
        ask: None,
        set_env: None,
        canonical: None,
        copy_source: None,
        lock_store: None,
        find_executable: None,
        run: None,
        module_build_id: None,
        builtin_extensions: Some(builtins),
        check_conflicts_builtin: None,
        check_conflicts_installed: None,
        check_dependencies: None,
        verify_module: None,
        clone_file: None,
        model_sources: None,
        resolve_model_source: None,
        available_space: None,
    }
}

fn config(suffix: &'static [u8]) -> BainovaExtensionConfig {
    let empty = BainovaExtensionBytes::new(b"");
    BainovaExtensionConfig {
        build_id: BainovaExtensionBytes::new(b"bid"),
        api_version: BainovaExtensionBytes::new(b"0.3.2"),
        os_name: BainovaExtensionBytes::new(b"Linux"),
        module_suffix: BainovaExtensionBytes::new(suffix),
        user_data_directory: empty,
        builtin_models: BainovaExtensionBytes::new(b"[]"),
        user_cache_directory: empty,
    }
}

fn run(args: &[&[u8]], host: &BainovaExtensionHost) -> (BainovaExtensionStatus, i32) {
    let config = config(b".so");
    // SAFETY: every pointer is valid for the call.
    unsafe { extension_run(args, &config, host) }
}

#[test]
fn run_refuses_null_hosts() {
    let mut state = State::default();
    let host = table(&mut state);
    let config = config(b".so");
    // SAFETY: valid pointers.
    let result = unsafe { extension_run(&[], &config, &host) };
    assert_eq!(result, (BainovaExtensionStatus::Ok, 2));
    assert!(state.err.starts_with(b"error: 'bainova extension' requires a subcommand"));
    // SAFETY: null pointers are refused before any use.
    let result = unsafe { extension_run(&[], ptr::null(), &host) };
    assert_eq!(result.0, BainovaExtensionStatus::Internal);
    // SAFETY: as above.
    let result = unsafe { extension_run(&[], &config, ptr::null()) };
    assert_eq!(result.0, BainovaExtensionStatus::Internal);
}

#[test]
fn a_panic_is_internal() {
    let mut state = State::default();
    let host = table(&mut state);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = run(&[b"--test-panic"], &host);
    std::panic::set_hook(hook);
    assert_eq!(result.0, BainovaExtensionStatus::Internal);
}

#[test]
fn host_statuses_reach_the_caller() {
    let mut state = State { write_status: HOST_STOPPED, ..State::default() };
    let host = table(&mut state);
    assert_eq!(run(&[b"--help"], &host).0, BainovaExtensionStatus::Stopped);
    let mut state = State::default();
    let mut host = table(&mut state);
    host.write = None;
    assert_eq!(run(&[b"--help"], &host).0, BainovaExtensionStatus::Internal);

    // A missing callback the command needs is a caller bug.
    let _env = env::lock();
    let root = crate::fs::scratch("abi-missing");
    env::set("BAINOVA_EXTENSIONS_DIR", Some(&root));
    let mut state = State::default();
    let host = table(&mut state);
    assert_eq!(run(&[b"remove", b"x"], &host).0, BainovaExtensionStatus::Internal);
    env::set("BAINOVA_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn store_read_reports_the_directory_then_entries() {
    let _env = env::lock();
    let root = crate::fs::scratch("abi-store");
    env::set("BAINOVA_EXTENSIONS_DIR", Some(&root));
    let call = |state: &mut State| {
        let config = config(b".so");
        // SAFETY: every pointer is valid for the call.
        unsafe {
            bainova_extension_store_read(
                &config,
                Some(directory),
                Some(entry),
                Some(sink),
                (state as *mut State).cast(),
            )
        }
    };
    let mut state = State::default();
    assert_eq!(call(&mut state), BainovaExtensionStatus::Ok);
    assert_eq!(state.directories, [crate::fs::bytes(&root)]);
    assert!(state.entries.is_empty());
    std::fs::write(
        root.join("installed.json"),
        br#"{"schema":1,"extensions":[{"name":"a"},{"name":"b"}]}"#,
    )
    .unwrap();
    let mut state = State::default();
    assert_eq!(call(&mut state), BainovaExtensionStatus::Ok);
    assert_eq!(state.entries, [b"a".to_vec(), b"b".to_vec()]);
    let mut state = State { stop: 1, ..State::default() };
    assert_eq!(call(&mut state), BainovaExtensionStatus::Stopped);
    assert_eq!(state.entries, [b"a".to_vec()]);
    std::fs::write(root.join("installed.json"), br#"{"schema":2}"#).unwrap();
    let mut state = State::default();
    assert_eq!(call(&mut state), BainovaExtensionStatus::Rejected);
    assert_eq!(state.directories.len(), 1, "the directory survives a failed read");
    assert!(state.message.ends_with(b"installed.json: unsupported schema"));

    let config = config(b".so");
    // SAFETY: null callbacks are refused before any call.
    let status = unsafe {
        bainova_extension_store_read(&config, None, Some(entry), Some(sink), ptr::null_mut())
    };
    assert_eq!(status, BainovaExtensionStatus::Internal);
    env::set("BAINOVA_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn model_run_checks_like_extension_run() {
    let mut state = State::default();
    let host = table(&mut state);
    let config = config(b".so");
    // SAFETY: valid pointers.
    let result = unsafe { model_run(&[], &config, &host) };
    assert_eq!(result, (BainovaExtensionStatus::Ok, 2));
    assert!(state.err.starts_with(b"error: 'bainova model' requires a subcommand"));
    // SAFETY: a null host is refused before any use.
    let result = unsafe { model_run(&[], &config, ptr::null()) };
    assert_eq!(result.0, BainovaExtensionStatus::Internal);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    // SAFETY: as above.
    let result = unsafe { model_run(&[b"--test-panic"], &config, &host) };
    std::panic::set_hook(hook);
    assert_eq!(result.0, BainovaExtensionStatus::Internal);

    // `list` needs the model sources, which this table leaves out.
    let _env = env::lock();
    let root = crate::fs::scratch("abi-model");
    env::set("BAINOVA_MODELS_DIR", Some(&root));
    env::set("BAINOVA_EXTENSIONS_DIR", Some(&root.join("extensions")));
    // SAFETY: as above.
    let result = unsafe { model_run(&[b"list"], &config, &host) };
    assert_eq!(result.0, BainovaExtensionStatus::Internal);
    env::set("BAINOVA_MODELS_DIR", None);
    env::set("BAINOVA_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn resolve_arguments_reports_each_replacement() {
    let _env = env::lock();
    let root = crate::fs::scratch("abi-arguments");
    env::set("BAINOVA_MODELS_DIR", Some(&root));
    env::set("BAINOVA_EXTENSIONS_DIR", Some(&root.join("extensions")));
    std::fs::write(
        root.join("installed.json"),
        br#"{"schema":1,"models":[{"id":"m","components":[{"option":"--model","entry":"a/b"}]}]}"#,
    )
    .unwrap();
    let call = |state: &mut State, args: &[&[u8]]| {
        let (config, host) = (config(b".so"), table(state));
        let mut replaced = Vec::new();
        // SAFETY: every pointer is valid for the call.
        let result = unsafe {
            model_resolve_arguments(args, &config, &host, &mut |index, value| {
                replaced.push((index, value.to_vec()));
            })
        };
        state.replaced = replaced;
        result
    };
    let args: [&[u8]; 8] = [b"bainova", b"serve", b"--model", b"m", b"-m", b"x", b"--model=m", b"-m"];
    let mut state = State::default();
    assert_eq!(call(&mut state, &args).0, BainovaExtensionStatus::Ok);
    let path = crate::fs::bytes(&root.join("m").join("a").join("b")).to_vec();
    let prefixed = [&b"--model="[..], &path].concat();
    assert_eq!(state.replaced, [(3, path.clone()), (6, prefixed)]);
    // A reference asks for the model sources, which this table leaves out.
    let mut state = State::default();
    let reference: [&[u8]; 4] = [b"bainova", b"serve", b"-m", b"a/b"];
    assert_eq!(call(&mut state, &reference).0, BainovaExtensionStatus::Internal);
    // A known model that is not installed.
    std::fs::write(root.join("installed.json"), br#"{"schema":1,"models":[]}"#).unwrap();
    let mut state = State::default();
    let missing: [&[u8]; 4] = [b"bainova", b"serve", b"-m", b"Qwen/x"];
    let _ = call(&mut state, &missing);
    for skipped in [&b"model"[..], b"extension", b"help"] {
        let mut state = State::default();
        let args: [&[u8]; 4] = [b"bainova", skipped, b"--model", b"m"];
        assert_eq!(call(&mut state, &args).0, BainovaExtensionStatus::Ok);
        assert!(state.replaced.is_empty());
    }
    env::set("BAINOVA_MODELS_DIR", None);
    env::set("BAINOVA_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

unsafe extern "C" fn space(_: *mut c_void, _: BainovaExtensionBytes, bytes: *mut u64) -> c_int {
    // SAFETY: the crate passes a writable value.
    unsafe { *bytes = 1 << 40 };
    HOST_OK
}

#[test]
fn hub_exports_answer_through_sinks() {
    let mut state = State::default();
    let context = (&mut state as *mut State).cast();
    let some_sink = Some(sink as unsafe extern "C" fn(*mut c_void, *const u8, usize));
    // SAFETY: valid ranges, and a sink valid for the call.
    let status =
        unsafe { bainova_model_hub_escape(BainovaExtensionBytes::new(b"a b/c"), some_sink, context) };
    assert_eq!((status, state.message.as_slice()), (BainovaExtensionStatus::Ok, &b"a%20b/c"[..]));
    let _env = env::lock();
    env::set("HF_ENDPOINT", Some(std::path::Path::new("https://hub.test/")));
    // SAFETY: as above.
    let status = unsafe { bainova_model_hub_endpoint(some_sink, context) };
    assert_eq!(
        (status, state.message.as_slice()),
        (BainovaExtensionStatus::Ok, &b"https://hub.test"[..])
    );
    env::set("HF_ENDPOINT", None);
    let config = config(b".so");
    // SAFETY: as above; a non-UTF-8 URL fails before any connection.
    let status = unsafe {
        bainova_model_hub_get(
            &config,
            BainovaExtensionBytes::new(b"\xff"),
            10,
            some_sink,
            some_sink,
            context,
        )
    };
    assert_eq!(status, BainovaExtensionStatus::Rejected);
    assert_eq!(state.message, b"cannot read \xff: invalid_request");
    // SAFETY: a null sink is refused.
    let status = unsafe { bainova_model_hub_endpoint(None, context) };
    assert_eq!(status, BainovaExtensionStatus::Internal);

    // A fetch of nothing needs no transfer, and a broken item is refused.
    let root = crate::fs::scratch("abi-fetch");
    let mut host = table(&mut state);
    host.available_space = Some(space);
    let store = BainovaExtensionBytes::new(crate::fs::bytes(&root));
    // SAFETY: as above.
    let status = unsafe {
        bainova_model_fetch(ptr::null(), 0, store, 4, 1 << 20, &config, &host, some_sink, context)
    };
    assert_eq!(status, BainovaExtensionStatus::Ok);
    assert!(root.join("blobs").is_dir() && root.join("downloads").is_dir());
    let broken = [BainovaModelItem {
        repo: BainovaExtensionBytes { data: ptr::null(), len: 1 },
        revision: BainovaExtensionBytes::new(b""),
        path: BainovaExtensionBytes::new(b""),
        sha256: BainovaExtensionBytes::new(b""),
        size: 0,
    }];
    // SAFETY: as above; the null range is refused.
    let status = unsafe {
        bainova_model_fetch(broken.as_ptr(), 1, store, 4, 1 << 20, &config, &host, some_sink, context)
    };
    assert_eq!(status, BainovaExtensionStatus::Internal);
    let _ = std::fs::remove_dir_all(root);
}
