//! C ABI for the `/v1/audio/speech/stream` WebSocket protocol. The session
//! owns all protocol state; the host owns the socket and the speech service.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod config;
mod segments;
mod session;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::ffi::c_void;

use bainova_ffi::{guard, input};
use session::{Call, Host, Session};

/// Opaque speech stream handle. Single-threaded: one receive loop drives it.
pub struct BainovaSpeechStream {
    inner: Session,
    host: CHost,
}

#[repr(C)]
pub enum BainovaSpeechCall {
    Ok = 0,
    Failed = 1,
    Threw = 2,
}

pub type BainovaSpeechSinkFn = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> bool;
pub type BainovaSpeechBytesFn = unsafe extern "C" fn(*mut c_void, *const u8, usize);
pub type BainovaSpeechValidateFn = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    BainovaSpeechBytesFn,
    *mut c_void,
) -> BainovaSpeechCall;
pub type BainovaSpeechSynthesizeFn = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    BainovaSpeechSinkFn,
    *mut c_void,
    *mut bool,
    BainovaSpeechBytesFn,
    *mut c_void,
) -> BainovaSpeechCall;

#[repr(C)]
pub struct BainovaSpeechStreamService {
    pub model_id: *const u8,
    pub model_id_len: usize,
    pub sample_rate: u32,
    pub task_base: bool,
    pub task_voice_design: bool,
    pub task_custom_voice: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BainovaSpeechStreamHost {
    pub context: *mut c_void,
    pub send_text: Option<BainovaSpeechSinkFn>,
    pub send_binary: Option<BainovaSpeechSinkFn>,
    pub cancelled: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
    pub log_info: Option<BainovaSpeechBytesFn>,
    pub validate: Option<BainovaSpeechValidateFn>,
    pub synthesize: Option<BainovaSpeechSynthesizeFn>,
}

/// A `BainovaSpeechStreamHost` whose callbacks are all present.
struct CHost(BainovaSpeechStreamHost);

type Sink<'a> = &'a mut dyn FnMut(&[u8]) -> bool;

#[allow(unsafe_code)]
unsafe extern "C" fn set_error(error_ctx: *mut c_void, data: *const u8, len: usize) {
    guard((), || {
        // SAFETY: `error_ctx` is the `String` that the running host call borrows.
        let error = unsafe { (error_ctx as *mut String).as_mut() };
        // SAFETY: the host provides `len` readable bytes (or len == 0).
        if let (Some(error), Some(bytes)) = (error, unsafe { input(data, len) }) {
            *error = String::from_utf8_lossy(bytes).into_owned();
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_audio(ctx: *mut c_void, data: *const u8, len: usize) -> bool {
    guard(false, || {
        // SAFETY: `ctx` is the `Sink` that the running `synthesize` borrows.
        let sink = unsafe { (ctx as *mut Sink).as_mut() };
        // SAFETY: the host provides `len` readable bytes (or len == 0).
        match (sink, unsafe { input(data, len) }) {
            (Some(sink), Some(bytes)) => sink(bytes),
            _ => false,
        }
    })
}

/// Runs a host call with an error string for its `on_error`.
fn with_error(run: impl FnOnce(*mut c_void) -> BainovaSpeechCall) -> Call {
    let mut error = String::new();
    match run((&mut error as *mut String).cast()) {
        BainovaSpeechCall::Ok => Call::Ok,
        BainovaSpeechCall::Failed => Call::Failed(error),
        BainovaSpeechCall::Threw => Call::Threw(error),
    }
}

// `bainova_speech_stream_new`'s caller keeps the callbacks and context valid.
#[allow(unsafe_code)]
impl Host for CHost {
    fn send_text(&self, text: &str) -> bool {
        // SAFETY: valid callbacks and context; the bytes are borrowed for the call.
        unsafe { self.0.send_text.expect("validated")(self.0.context, text.as_ptr(), text.len()) }
    }

    fn send_binary(&self, data: &[u8]) -> bool {
        // SAFETY: valid callbacks and context; the bytes are borrowed for the call.
        unsafe { self.0.send_binary.expect("validated")(self.0.context, data.as_ptr(), data.len()) }
    }

    fn cancelled(&self) -> bool {
        // SAFETY: valid callbacks and context; the bytes are borrowed for the call.
        unsafe { self.0.cancelled.expect("validated")(self.0.context) }
    }

    fn log_info(&self, line: &str) {
        // SAFETY: valid callbacks and context; the bytes are borrowed for the call.
        unsafe { self.0.log_info.expect("validated")(self.0.context, line.as_ptr(), line.len()) }
    }

    fn validate(&self, body: &str) -> Call {
        let (validate, context) = (self.0.validate.expect("validated"), self.0.context);
        let (data, len) = (body.as_ptr(), body.len());
        // SAFETY: as above; the error string outlives the call.
        with_error(|error| unsafe { validate(context, data, len, set_error, error) })
    }

    fn synthesize(&self, body: &str, chunked: &Cell<bool>, sink: Sink) -> Call {
        let (synthesize, context) = (self.0.synthesize.expect("validated"), self.0.context);
        let (data, len, chunked) = (body.as_ptr(), body.len(), chunked.as_ptr());
        let mut sink = sink;
        let audio = (&mut sink as *mut Sink).cast();
        // SAFETY: as above; `sink`, `chunked` and the error string outlive the call.
        with_error(|error| unsafe {
            synthesize(context, data, len, on_audio, audio, chunked, set_error, error)
        })
    }
}

/// Creates a session, or returns null on invalid input.
///
/// # Safety
/// `service` and `host` are null or valid for this call, and `model_id`
/// points to `model_id_len` readable bytes. The host's callbacks
/// and context stay valid until the handle is freed and never re-enter it.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_speech_stream_new(
    service: *const BainovaSpeechStreamService,
    host: *const BainovaSpeechStreamHost,
) -> *mut BainovaSpeechStream {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller passes null or valid pointers.
        let (Some(service), Some(host)) = (unsafe { service.as_ref() }, unsafe { host.as_ref() })
        else {
            return std::ptr::null_mut();
        };
        let complete = host.send_text.is_some()
            && host.send_binary.is_some()
            && host.cancelled.is_some()
            && host.log_info.is_some()
            && host.validate.is_some()
            && host.synthesize.is_some();
        // SAFETY: the caller provides `model_id_len` readable bytes.
        let model_id = unsafe { input(service.model_id, service.model_id_len) };
        let (true, Some(model_id)) = (complete, model_id) else {
            return std::ptr::null_mut();
        };
        let inner = Session::new(config::Service {
            model_id: String::from_utf8_lossy(model_id).into_owned(),
            sample_rate: service.sample_rate,
            task_base: service.task_base,
            task_voice_design: service.task_voice_design,
            task_custom_voice: service.task_custom_voice,
        });
        Box::into_raw(Box::new(BainovaSpeechStream { inner, host: CHost(*host) }))
    })
}

bainova_ffi::export_free! {
    /// Frees a session. Null is a no-op.
    /// `handle` comes from `bainova_speech_stream_new`.
    bainova_speech_stream_free(BainovaSpeechStream)
}

/// Handles one client text message and returns 0 to keep reading, 1000 to
/// end the session, or 1011 to close it as failed (also on invalid input or
/// a panic).
///
/// # Safety
/// `stream` is null or a live handle, and `raw` points to `len` readable
/// bytes (or is null at length 0).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bainova_speech_stream_handle(
    stream: *mut BainovaSpeechStream,
    raw: *const u8,
    len: usize,
) -> u16 {
    guard(session::FAILED, || {
        // SAFETY: the caller passes a live, unaliased handle and `len`
        // readable bytes.
        match (unsafe { stream.as_mut() }, unsafe { input(raw, len) }) {
            (Some(stream), Some(raw)) => stream.inner.handle(&stream.host, raw),
            _ => session::FAILED,
        }
    })
}
