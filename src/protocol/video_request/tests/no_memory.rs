//! Allocation failures never abort. A global allocator refuses a second live
//! block of 8 MiB or more while armed, so the first large value the parser
//! builds fits and the next one fails; in `ALL` mode it refuses every block.
#![allow(unsafe_code)]

use bainova_ffi::testing::{OneBigBlock, armed, refuse_all};
use bainova_video_request::{
    BainovaVideoAccepted, BainovaVideoDecode, BainovaVideoHost, BainovaVideoRequest, BainovaVideoText,
    bainova_video_decode,
};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

/// `normalize_model` sets `ALL`, failing every allocation after the parse.
static ALL_AFTER_PARSE: AtomicBool = AtomicBool::new(false);

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

unsafe extern "C" fn normalize(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    if ALL_AFTER_PARSE.load(SeqCst) {
        refuse_all(true);
    }
    0
}
unsafe extern "C" fn duration(
    _: *mut c_void,
    _: *const u8,
    _: usize,
    frames: *mut i32,
    _: *mut BainovaVideoText,
) -> c_int {
    // SAFETY: the decoder passes a writable frame count.
    unsafe { *frames = 22 };
    0
}
unsafe extern "C" fn accept(_: *mut c_void, _: *const BainovaVideoAccepted) -> c_int {
    0
}
unsafe extern "C" fn reject(
    context: *mut c_void,
    status: i32,
    code: *const u8,
    code_len: usize,
    message: *const u8,
    len: usize,
) {
    // SAFETY: the context is the test's `Vec`, reserved beforehand; the
    // decoder passes readable byte ranges.
    unsafe {
        let out = &mut *context.cast::<Vec<u8>>();
        out.extend_from_slice(status.to_string().as_bytes());
        out.push(b' ');
        out.extend_from_slice(std::slice::from_raw_parts(code, code_len));
        out.push(b' ');
        out.extend_from_slice(std::slice::from_raw_parts(message, len));
    }
}

fn decode(
    content_type: &[u8],
    body: &[u8],
    all: bool,
    after_parse: bool,
) -> (BainovaVideoDecode, String) {
    let host = BainovaVideoHost {
        normalize_model: Some(normalize),
        duration_frames: Some(duration),
        accept: Some(accept),
        reject: Some(reject),
    };
    let request = BainovaVideoRequest {
        content_type: BainovaVideoText::new(content_type),
        body: BainovaVideoText::new(body),
    };
    let mut rejection = Vec::with_capacity(256);
    ALL_AFTER_PARSE.store(after_parse, SeqCst);
    let status = armed(|| {
        refuse_all(all);
        // SAFETY: every pointer is valid for the call.
        unsafe { bainova_video_decode(&request, &host, (&raw mut rejection).cast()) }
    });
    ALL_AFTER_PARSE.store(false, SeqCst);
    (status, String::from_utf8_lossy(&rejection).into_owned())
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn allocation_failures_do_not_abort() {
    let rejected = |message: &str| (BainovaVideoDecode::Rejected, message.to_string());
    // The second large string fails while the parser builds it, which C++
    // caught as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"model":"{big}","prompt":"{big}"}}"#);
    assert_eq!(
        decode(b"", body.as_bytes(), false, false),
        rejected("400 parse_error request body must be valid JSON")
    );
    // The same in the multipart `bainova` field.
    let form =
        format!("--b\r\nContent-Disposition: form-data; name=\"bainova\"\r\n\r\n{body}\r\n--b--\r\n");
    let content_type = b"multipart/form-data; boundary=b";
    assert_eq!(
        decode(content_type, form.as_bytes(), false, false),
        rejected("400 invalid_multipart_form multipart 'bainova' field must contain valid JSON")
    );
    // The multipart parser copies each field name.
    let form = b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\np\r\n--b--\r\n";
    assert_eq!(
        decode(content_type, form, true, false),
        (BainovaVideoDecode::MultipartInternal, String::new())
    );
    // After the parse, writing numeric seconds fails.
    let body = br#"{"model":"minimax-h3","prompt":"p","seconds":5}"#;
    assert_eq!(decode(b"", body, false, true), (BainovaVideoDecode::NoMemory, String::new()));
}
