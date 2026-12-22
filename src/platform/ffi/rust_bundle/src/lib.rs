//! The single static library that C++ links. Two Rust static libraries in one
//! binary would each carry their own standard library, so every component
//! crate is linked here instead.

#![deny(unsafe_code)]

// Linking a component keeps its `#[unsafe(no_mangle)]` C functions in the
// static library; an unused dependency would not be linked at all.
extern crate bainova_audio_decode;
extern crate bainova_base64;
extern crate bainova_cache_manifest;
extern crate bainova_chat_request;
extern crate bainova_chat_response;
extern crate bainova_cli;
extern crate bainova_crypto;
extern crate bainova_embedding_request;
extern crate bainova_extension_manager;
extern crate bainova_generation_parse;
extern crate bainova_gguf;
extern crate bainova_http;
extern crate bainova_http_client;
extern crate bainova_http_server;
extern crate bainova_image_request;
extern crate bainova_jpeg_decode;
extern crate bainova_json;
extern crate bainova_json_schema;
extern crate bainova_logit_sampler;
extern crate bainova_metrics;
extern crate bainova_png;
extern crate bainova_realtime_voice;
extern crate bainova_safetensors;
extern crate bainova_speech_request;
extern crate bainova_speech_stream;
extern crate bainova_tokenizer_json;
extern crate bainova_video_jobs;
extern crate bainova_video_request;
extern crate bainova_websocket;
