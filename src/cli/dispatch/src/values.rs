//! Option values the typed requests carry: a value that is not `set` keeps
//! the C++ default, so defaults live only on the C++ side.

use crate::abi::BainovaCliBytes;

/// A string option; `set` false keeps the C++ default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BainovaCliString {
    pub set: bool,
    pub value: BainovaCliBytes,
}

/// An unsigned option; `set` false keeps the C++ default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BainovaCliUnsigned {
    pub set: bool,
    pub value: u64,
}

/// A signed option; `set` false keeps the C++ default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BainovaCliSigned {
    pub set: bool,
    pub value: i64,
}

/// A `float` option; `set` false keeps the C++ default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BainovaCliFloat {
    pub set: bool,
    pub value: f32,
}

pub(crate) fn string(value: &Option<Vec<u8>>) -> BainovaCliString {
    match value {
        Some(value) => BainovaCliString { set: true, value: BainovaCliBytes::new(value) },
        None => BainovaCliString { set: false, value: BainovaCliBytes::EMPTY },
    }
}

pub(crate) fn unsigned(value: Option<u64>) -> BainovaCliUnsigned {
    BainovaCliUnsigned { set: value.is_some(), value: value.unwrap_or(0) }
}

pub(crate) fn signed(value: Option<i64>) -> BainovaCliSigned {
    BainovaCliSigned { set: value.is_some(), value: value.unwrap_or(0) }
}

pub(crate) fn float(value: Option<f32>) -> BainovaCliFloat {
    BainovaCliFloat { set: value.is_some(), value: value.unwrap_or(0.0) }
}

pub(crate) fn texts(values: &[Vec<u8>]) -> Vec<BainovaCliBytes> {
    values.iter().map(|value| BainovaCliBytes::new(value)).collect()
}
