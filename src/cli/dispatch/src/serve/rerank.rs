//! `bainova serve rerank` (`RerankServeConfig`).

use super::{Command, Outcome, ServedNames, add_served_model_names, parse_modality, texts};
use crate::abi::BainovaCliBytes;
use crate::parser::{Kind, Parser};
use crate::provider::Declared;

#[repr(C)]
pub struct BainovaCliServeRerank {
    pub model: BainovaCliBytes,
    pub served_model_names: *const BainovaCliBytes,
    pub served_model_name_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub served_model_names: Vec<Vec<u8>>,
}

/// The arrays a `BainovaCliServeRerank` points into.
pub(crate) struct Ffi {
    _names: Vec<BainovaCliBytes>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (BainovaCliServeRerank, Ffi) {
        let names = texts(&self.served_model_names);
        let config = BainovaCliServeRerank {
            model: BainovaCliBytes::new(&self.model),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
        };
        (config, Ffi { _names: names })
    }
}

pub(crate) struct Options {
    parser: Parser,
    model: usize,
    names: usize,
}

impl Command for Options {
    fn new(_: &[u8]) -> Self {
        let mut parser = Parser::new(
            b"bainova serve rerank",
            b"Serve reranking models (/v1/rerank, /v1/reranking, /rerank).",
        );
        let model = parser.add(
            b"-m",
            b"--model",
            b"DIR",
            b"Reranking model directory",
            b"Model",
            Kind::Bytes,
        );
        let names = add_served_model_names(&mut parser);
        Self { parser, model, names }
    }
    fn parser(&mut self) -> &mut Parser {
        &mut self.parser
    }
}

pub(crate) fn parse(
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> Outcome<Config> {
    let mut options = Options::new(b"rerank");
    let mut names = ServedNames::default();
    let names_index = options.names;
    let parsed = parse_modality(
        &mut options.parser,
        false,
        declared,
        args,
        float,
        &mut |index, _, value| {
            if index == names_index { names.add(value) } else { Ok(()) }
        },
    )?;
    Ok(parsed.map(|(server, tokens, parsed)| {
        let config = Config {
            model: parsed.bytes(options.model).unwrap_or_default(),
            served_model_names: names.0,
        };
        (server, tokens, config)
    }))
}
