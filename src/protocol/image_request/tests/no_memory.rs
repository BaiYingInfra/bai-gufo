//! Allocation failures never abort. A global allocator refuses a second live
//! block of 8 MiB or more while armed, so the first large value the parser
//! builds fits and the next one fails; in `ALL` mode it refuses every block.
#![allow(unsafe_code)]

use bainova_ffi::testing::{OneBigBlock, armed, refuse_all};
use bainova_image_request::{
    BainovaImageAccepted, BainovaImageDecode, BainovaImageHost, BainovaImageLoras, BainovaImageOptions,
    BainovaImageRequest, BainovaImageText, bainova_image_decode,
};
use std::ffi::{c_int, c_void};

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

unsafe extern "C" fn serves(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    1
}
unsafe extern "C" fn load(
    _: *mut c_void,
    _: i32,
    _: *const u8,
    _: usize,
    _: *mut i32,
    _: *mut i32,
) -> c_int {
    0
}
unsafe extern "C" fn accept(_: *mut c_void, _: *const BainovaImageAccepted) -> c_int {
    0
}
unsafe extern "C" fn reject(context: *mut c_void, status: i32, message: *const u8, len: usize) {
    // SAFETY: the context is the test's `String`, and the decoder passes a
    // readable byte range.
    unsafe {
        let message = std::slice::from_raw_parts(message, len);
        *context.cast::<String>() = format!("{status} {}", String::from_utf8_lossy(message));
    }
}

fn decode(api: i32, content_type: &[u8], body: &[u8], all: bool) -> (BainovaImageDecode, String) {
    let host = BainovaImageHost {
        serves_model: Some(serves),
        load_image: Some(load),
        accept: Some(accept),
        reject: Some(reject),
    };
    let request = BainovaImageRequest {
        api,
        content_type: BainovaImageText::new(content_type),
        body: BainovaImageText::new(body),
        loras: BainovaImageLoras { names: std::ptr::null(), paths: std::ptr::null(), count: 0 },
    };
    let mut options = BainovaImageOptions::default();
    let mut rejection = String::with_capacity(64);
    let status = armed(|| {
        refuse_all(all);
        // SAFETY: every pointer is valid for the call.
        unsafe { bainova_image_decode(&request, &mut options, &host, (&raw mut rejection).cast()) }
    });
    (status, rejection)
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn allocation_failures_do_not_abort() {
    // The second large string fails while the parser builds it, which C++
    // answered as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"prompt":"{big}","user":"{big}"}}"#);
    let rejected = |message: &str| (BainovaImageDecode::Rejected, message.to_string());
    assert_eq!(decode(0, b"", body.as_bytes(), false), rejected("400 std::bad_alloc"));
    assert_eq!(
        decode(2, b"", body.as_bytes(), false),
        rejected("400 invalid JSON: std::bad_alloc")
    );
    // The parsed array is one large block; the adapters reserved for it are
    // a second one.
    let entries = vec!["0"; 600_000].join(",");
    let body = format!(r#"{{"prompt":"p","loras":[{entries}]}}"#);
    assert_eq!(decode(0, b"", body.as_bytes(), false), (BainovaImageDecode::NoMemory, String::new()));
    // The multipart parser copies the boundary first.
    let form = b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\np\r\n--b--\r\n";
    let content_type = b"multipart/form-data; boundary=b";
    assert_eq!(
        decode(1, content_type, form, true),
        (BainovaImageDecode::MultipartInternal, String::new())
    );
}
