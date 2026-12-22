//! `bainova extension` and `bainova model`: installs, updates, removes and lists
//! extension modules and model weights, with the checks, check order and
//! messages of the C++ commands they replace
//! (src/cli/extension/{extension,store,registry}.cpp at bainova-org/bainova#1513,
//! src/cli/model/{catalog,source,store,model}.cpp at bainova-org/bainova#1516).
//! The registry metadata, SHA-256 and the HTTPS and Hugging Face transfers
//! run here (`transfer`); console output, the platform facilities, module
//! loading and the model sources stay C++ and run through the host; see
//! include/bainova/extension_manager.h. `bainova-cli` runs the commands.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod build;
mod cli;
mod command;
mod config;
mod digest;
mod error;
mod fetch;
mod fields;
mod fs;
mod host;
mod index;
mod model;
mod sdk;
mod source;
mod store;
mod transfer;
mod version;

pub use abi::{
    BainovaExtensionBytes, BainovaExtensionConfig, BainovaExtensionHost, BainovaExtensionInstalled,
    BainovaExtensionStatus, BainovaModelItem, extension_run, bainova_extension_store_read, bainova_model_fetch,
    bainova_model_hub_endpoint, bainova_model_hub_escape, bainova_model_hub_get, model_resolve_arguments,
    model_run,
};
