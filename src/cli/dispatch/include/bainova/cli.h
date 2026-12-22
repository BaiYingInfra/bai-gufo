#ifndef BAINOVA_CLI_H_
#define BAINOVA_CLI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "bainova/extension_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `bainova` command dispatcher (src/cli/dispatch).
   src/cli/main.cpp hands the command line to bainova_cli_main, which replaces
   `--model` values, prints the top-level help and version, runs the commands
   written in Rust, reads the command lines of every other command with
   clap and calls the host to run them. Host callbacks are
   noexcept and flush their output before returning, so Rust and C++ output
   keeps its order. Bytes are borrowed for the call. */

/* A byte range; `data` may be null only when `len` is 0. */
typedef struct BainovaCliBytes {
  const uint8_t* data;
  size_t len;
} BainovaCliBytes;

/* Writes the startup banner for the arguments after the program name. */
typedef void (*BainovaCliBannerFn)(const BainovaCliBytes* options, size_t count);

/* Writes the extension lines that follow `bainova --version`, or stops the
   built-in registries from loading installed extension modules. */
typedef void (*BainovaCliPrintFn)(void);

/* An `ext::Registry` with the built-in extensions registered, as each
   command that reads provider options built one before reading its command
   line. */
typedef struct BainovaCliRegistry BainovaCliRegistry;
typedef BainovaCliRegistry* (*BainovaCliOpenRegistryFn)(void);
typedef void (*BainovaCliCloseRegistryFn)(BainovaCliRegistry* registry);

/* An option providers declare for a command (src/cli/provider_options.hpp):
   `--name`, a boolean when it is a bare flag or `--name=value`, the value
   hint and the help text with the declaring providers. */
typedef struct BainovaCliProviderOption {
  BainovaCliBytes name;
  bool boolean;
  BainovaCliBytes value_hint;
  BainovaCliBytes description;
} BainovaCliProviderOption;
typedef void (*BainovaCliProviderOptionFn)(void* context,
                                        const BainovaCliProviderOption* option);
/* Calls `add` with `context` for each option the available providers of
   `command`'s capability declare for it, in name order. */
typedef void (*BainovaCliProviderOptionsFn)(BainovaCliRegistry* registry,
                                         BainovaCliBytes command, void* context,
                                         BainovaCliProviderOptionFn add);

/* Reads the whole of `text` as `std::stof` (`parse_float`) or
   `std::from_chars` (`parse_float_chars`) does; false when it fails. */
typedef bool (*BainovaCliParseFloatFn)(BainovaCliBytes text, float* value);

/* The parsed command lines. Values keep the command's defaults when an
   option was not given; `provider_options` are the `--name[=value]` tokens
   `ext::ParseOptions` reads; `positionals` are the other arguments. The
   host validates and runs them as the C++ commands did after parsing, and
   returns the exit code. */
/* An option value; one whose `set` is false keeps the C++ default. */
typedef struct BainovaCliString {
  bool set;
  BainovaCliBytes value;
} BainovaCliString;

typedef struct BainovaCliUnsigned {
  bool set;
  uint64_t value;
} BainovaCliUnsigned;

typedef struct BainovaCliSigned {
  bool set;
  int64_t value;
} BainovaCliSigned;

typedef struct BainovaCliFloat {
  bool set;
  float value;
} BainovaCliFloat;

/* `sampling::SamplingConfig`; the options that are set are the ones the
   command line supplied (`sampling::SamplingOverrides`). */
typedef struct BainovaCliSampling {
  BainovaCliFloat temperature;
  BainovaCliSigned top_k;
  BainovaCliFloat top_p;
  BainovaCliFloat min_p;
  BainovaCliUnsigned min_keep;
  BainovaCliSigned seed;
  BainovaCliFloat repeat_penalty;
  BainovaCliUnsigned repeat_last_n;
  BainovaCliFloat frequency_penalty;
  BainovaCliFloat presence_penalty;
} BainovaCliSampling;

typedef struct BainovaCliDecideRequest {
  BainovaCliBytes model;
  BainovaCliBytes mmproj;
  BainovaCliBytes request;
  uint64_t context;
  bool jsonl;
  const BainovaCliBytes* provider_options;
  size_t provider_option_count;
} BainovaCliDecideRequest;
typedef int32_t (*BainovaCliDecideFn)(BainovaCliRegistry* registry,
                                   const BainovaCliDecideRequest* request);

typedef struct BainovaCliTranscribeRequest {
  BainovaCliBytes model;
  BainovaCliBytes mmproj;
  BainovaCliBytes audio;
  BainovaCliBytes language;
  BainovaCliBytes prompt;
  BainovaCliBytes format;
  uint64_t max_tokens;
  uint64_t context;
  uint64_t repeat;
  uint64_t warmup;
  bool live;
  const BainovaCliBytes* positionals;
  size_t positional_count;
  const BainovaCliBytes* provider_options;
  size_t provider_option_count;
} BainovaCliTranscribeRequest;
typedef int32_t (*BainovaCliTranscribeFn)(BainovaCliRegistry* registry,
                                       const BainovaCliTranscribeRequest* request);

typedef struct BainovaCliSpeakRequest {
  BainovaCliBytes model;
  BainovaCliBytes mmproj;
  BainovaCliBytes text;
  BainovaCliBytes audio;
  BainovaCliBytes mode;
  BainovaCliBytes system;
  BainovaCliBytes tools;
  bool reasoning;
  BainovaCliBytes language;
  BainovaCliBytes voice;
  BainovaCliBytes output;
  BainovaCliBytes format;
  uint64_t max_frames;
  uint64_t context;
  float temperature;
  int32_t top_k;
  uint64_t seed;
  const BainovaCliBytes* positionals;
  size_t positional_count;
} BainovaCliSpeakRequest;
typedef int32_t (*BainovaCliSpeakFn)(const BainovaCliSpeakRequest* request);

/* A preset override; `set` false keeps the preset's value. */
typedef struct BainovaCliVideoOverride {
  bool set;
  int32_t value;
} BainovaCliVideoOverride;

/* `prompt` is the positionals joined with spaces. Without `has_manifest`,
   the pinned source manifest; empty report paths derive from the output. */
typedef struct BainovaCliVideoRequest {
  BainovaCliBytes model;
  BainovaCliBytes output;
  BainovaCliBytes preset;
  BainovaCliBytes first_frame;
  BainovaCliBytes last_frame;
  uint64_t seed;
  BainovaCliVideoOverride width;
  BainovaCliVideoOverride height;
  BainovaCliVideoOverride output_width;
  BainovaCliVideoOverride output_height;
  BainovaCliVideoOverride frames;
  BainovaCliVideoOverride steps;
  BainovaCliVideoOverride blocks;
  BainovaCliVideoOverride reuse;
  BainovaCliBytes kernel;
  bool has_selected_frames;
  BainovaCliBytes selected_frames;
  BainovaCliBytes frames_dir;
  BainovaCliBytes latents_dir;
  bool no_audio;
  bool no_mux;
  bool has_manifest;
  BainovaCliBytes manifest;
  BainovaCliBytes parameters;
  BainovaCliBytes report;
  bool profile;
  BainovaCliBytes prompt;
} BainovaCliVideoRequest;
/* Sets `print_usage` when the usage follows the error it printed. */
typedef int32_t (*BainovaCliVideoFn)(const BainovaCliVideoRequest* request,
                                  bool* print_usage);

/* `NAME=VALUE`, as `--voice` and `--lora` give it. */
typedef struct BainovaCliServePair {
  BainovaCliBytes name;
  BainovaCliBytes value;
} BainovaCliServePair;

/* The options every modality shares (`ServeServerConfig`). Without `host`
   or `port`, the host applies `HOST` and `PORT` as before. `log_level` is
   already checked. */
typedef struct BainovaCliServeServer {
  BainovaCliString host;
  BainovaCliSigned port;
  BainovaCliUnsigned session_count;
  BainovaCliUnsigned max_connections;
  BainovaCliUnsigned max_request_bytes;
  bool verbose;
  BainovaCliString log_level;
} BainovaCliServeServer;

/* `bainova serve llm` (`TextServeConfig`). Without
   `max_pending_requests_per_client`, the host uses `max_pending_requests`;
   `cache_ram` is already checked: `off` or a byte count. */
typedef struct BainovaCliLoraFile {
  BainovaCliBytes path;
  float scale;
} BainovaCliLoraFile;

typedef struct BainovaCliLora {
  const BainovaCliLoraFile* files;
  size_t count;
  bool init_without_apply;
} BainovaCliLora;

typedef struct BainovaCliServeLlm {
  BainovaCliBytes model;
  BainovaCliLora lora;
  BainovaCliBytes vision_model_path;
  const BainovaCliBytes* served_model_names;
  size_t served_model_name_count;
  BainovaCliUnsigned max_context;
  bool enable_yarn;
  BainovaCliSigned max_tokens;
  BainovaCliSampling sampling;
  BainovaCliString reasoning_mode;
  BainovaCliString reasoning_effort;
  BainovaCliString preserve_thinking;
  BainovaCliSigned reasoning_budget;
  BainovaCliBytes speculative_backend;
  BainovaCliBytes dflash_model_path;
  BainovaCliBytes dspark_model_path;
  BainovaCliBytes mtp_model_path;
  bool draft_policy_given;
  bool draft_tokens_given;
  bool min_draft_tokens_given;
  bool prefill_chunk_given;
  BainovaCliUnsigned max_pending_requests;
  BainovaCliUnsigned max_pending_requests_per_client;
  BainovaCliUnsigned request_timeout_ms;
  BainovaCliUnsigned stall_timeout_ms;
  BainovaCliUnsigned max_output_bytes;
  BainovaCliUnsigned max_buffered_output_bytes;
  BainovaCliUnsigned max_buffered_output_bytes_total;
  BainovaCliString cache_ram;
  BainovaCliBytes cache_disk_directory;
  BainovaCliUnsigned cache_ram_reserve_bytes;
  BainovaCliUnsigned cache_disk_bytes;
  BainovaCliUnsigned cache_disk_staging_bytes;
  bool log_progress;
  BainovaCliBytes trace_path;
} BainovaCliServeLlm;

/* `bainova serve video`; without `manifest`, the pinned source manifest. */
typedef struct BainovaCliServeVideo {
  BainovaCliBytes model;
  BainovaCliString root;
  BainovaCliString manifest;
  BainovaCliUnsigned ttl_seconds;
  const BainovaCliBytes* served_model_names;
  size_t served_model_name_count;
} BainovaCliServeVideo;

/* `--lora-default NAME:SCALE`. */
typedef struct BainovaCliServeLoraDefault {
  BainovaCliBytes name;
  float scale;
} BainovaCliServeLoraDefault;

/* `bainova serve image`; `loras` in command-line order. */
typedef struct BainovaCliServeImage {
  BainovaCliBytes model;
  const BainovaCliBytes* served_model_names;
  size_t served_model_name_count;
  const BainovaCliServePair* loras;
  size_t lora_count;
  const BainovaCliServeLoraDefault* lora_defaults;
  size_t lora_default_count;
  BainovaCliUnsigned steps_default;
} BainovaCliServeImage;

/* `bainova serve tts` (`tts`) or `asr`. `voices` are in command-line order;
   the names of `voice_texts` and `voice_languages` are unique. */
typedef struct BainovaCliServeSpeech {
  bool tts;
  BainovaCliBytes model;
  BainovaCliBytes mmproj;
  uint64_t context;
  const BainovaCliBytes* served_model_names;
  size_t served_model_name_count;
  const BainovaCliServePair* voices;
  size_t voice_count;
  const BainovaCliServePair* voice_texts;
  size_t voice_text_count;
  const BainovaCliServePair* voice_languages;
  size_t voice_language_count;
} BainovaCliServeSpeech;

typedef struct BainovaCliServeEmbedding {
  BainovaCliBytes model;
  const BainovaCliBytes* served_model_names;
  size_t served_model_name_count;
  BainovaCliBytes default_prompt_name;
} BainovaCliServeEmbedding;

typedef struct BainovaCliServeDecision {
  BainovaCliBytes model;
  BainovaCliBytes mmproj;
  const BainovaCliBytes* served_model_names;
  size_t served_model_name_count;
  BainovaCliUnsigned context;
} BainovaCliServeDecision;

typedef struct BainovaCliServeRerank {
  BainovaCliBytes model;
  const BainovaCliBytes* served_model_names;
  size_t served_model_name_count;
} BainovaCliServeRerank;

/* An experimental media modality: `modality` is the subcommand,
   "audio-generation", "frame-postprocess" or "object-generation". */
typedef struct BainovaCliServeMedia {
  BainovaCliBytes modality;
  BainovaCliBytes model;
  BainovaCliString root;
  BainovaCliUnsigned ttl_seconds;
  const BainovaCliBytes* served_model_names;
  size_t served_model_name_count;
} BainovaCliServeMedia;

/* The parsed `bainova serve` command line: exactly one modality is non-null.
   `provider_options` were declared for `provider_command`, which is empty
   for video. */
typedef struct BainovaCliServeRequest {
  BainovaCliServeServer server;
  BainovaCliBytes provider_command;
  const BainovaCliBytes* provider_options;
  size_t provider_option_count;
  const BainovaCliServeLlm* llm;
  const BainovaCliServeVideo* video;
  const BainovaCliServeImage* image;
  const BainovaCliServeSpeech* speech;
  const BainovaCliServeEmbedding* embedding;
  const BainovaCliServeDecision* decision;
  const BainovaCliServeRerank* rerank;
  const BainovaCliServeMedia* media;
} BainovaCliServeRequest;
/* Validates the request, loads the model and serves until shutdown, over
   the registry the command opened; sets `print_usage` when the usage
   follows the error it printed. */
typedef int32_t (*BainovaCliServeFn)(BainovaCliRegistry* registry,
                                  const BainovaCliServeRequest* request,
                                  bool* print_usage);

/* The speculative options of `prompt`, `chat` and `bench`: `speculative` is
   set when `--speculative` was given, with its backend (empty for `none`
   and `off`); without it the draft models imply one. The deprecated
   `draft_*` values are set when given; the host warns and ignores them. */
typedef struct BainovaCliDraft {
  BainovaCliString speculative;
  BainovaCliBytes mtp_model;
  BainovaCliBytes dflash_model;
  BainovaCliBytes dspark_model;
  BainovaCliString draft_policy;
  BainovaCliUnsigned draft_tokens;
  BainovaCliUnsigned min_draft_tokens;
} BainovaCliDraft;

/* `bainova prompt` or `bainova chat` (`TextCommandLine`). `prompt` is `--prompt`
   joined with the positionals in argument order; chat leaves it, `file`,
   `raw` and `no_display_prompt` empty. */
typedef struct BainovaCliTextRequest {
  BainovaCliBytes model;
  BainovaCliUnsigned max_context;
  BainovaCliLora lora;
  BainovaCliBytes mmproj;
  const BainovaCliBytes* images;
  size_t image_count;
  bool add_vision_id;
  BainovaCliBytes prompt;
  BainovaCliBytes file;
  BainovaCliBytes system;
  BainovaCliUnsigned max_tokens;
  BainovaCliSampling sampling;
  BainovaCliString think;
  BainovaCliString reasoning_effort;
  BainovaCliString preserve_thinking;
  bool raw;
  bool no_display_prompt;
  BainovaCliDraft draft;
  bool verbose;
  bool cpu;
  const BainovaCliBytes* provider_options;
  size_t provider_option_count;
} BainovaCliTextRequest;
/* Checks and runs the command over the registry it opened; sets
   `print_usage` when the usage follows. */
typedef int32_t (*BainovaCliTextFn)(BainovaCliRegistry* registry,
                                 const BainovaCliTextRequest* request,
                                 bool* print_usage);

/* Token counts; `set` false keeps the default list. */
typedef struct BainovaCliSizes {
  bool set;
  const uint64_t* values;
  size_t count;
} BainovaCliSizes;

/* `bainova bench` (`BenchCommandLine`). */
typedef struct BainovaCliBenchRequest {
  BainovaCliBytes model;
  BainovaCliLora lora;
  BainovaCliSizes n_prompt;
  BainovaCliSizes n_gen;
  BainovaCliSizes n_depth;
  BainovaCliSizes concurrency;
  BainovaCliUnsigned repetitions;
  BainovaCliUnsigned validate_prefill;
  BainovaCliDraft draft;
  BainovaCliSampling sampling;
  bool enable_yarn;
  bool verbose;
  const BainovaCliBytes* provider_options;
  size_t provider_option_count;
} BainovaCliBenchRequest;
typedef int32_t (*BainovaCliBenchFn)(BainovaCliRegistry* registry,
                                  const BainovaCliBenchRequest* request,
                                  bool* print_usage);

/* `bainova probe`, which takes no options: prints the report. */
typedef int32_t (*BainovaCliProbeFn)(void);

/* `bainova diagnose` (`DiagnoseOptions`): every value is set, the defaults
   filled in. */
typedef struct BainovaCliDiagnoseRequest {
  bool json;
  bool fingerprint;
  BainovaCliBytes validate_artifact;
  BainovaCliBytes benchmark;
  BainovaCliBytes backends;
  uint32_t warmup;
  uint32_t repetitions;
  uint32_t duration_ms;
  BainovaCliBytes working_set_mib;
  BainovaCliBytes output;
  BainovaCliBytes section;
} BainovaCliDiagnoseRequest;
typedef int32_t (*BainovaCliDiagnoseFn)(const BainovaCliDiagnoseRequest* request);

typedef struct BainovaCliHost {
  BainovaCliBytes release_version;
  BainovaCliBytes revision;
  /* The `bainova eval` default dataset: the source-tree copy when it exists,
     otherwise the installed one. */
  BainovaCliBytes eval_source_data;
  BainovaCliBytes eval_installed_data;
  BainovaCliBannerFn print_banner;
  BainovaCliPrintFn print_extension_diagnostics;
  BainovaCliTextFn prompt;
  BainovaCliTextFn chat;
  BainovaCliBenchFn bench;
  BainovaCliDiagnoseFn diagnose;
  BainovaCliProbeFn probe;
  /* `bainova extension`, `bainova model` and `--model` run in Rust over this
     configuration and host (include/bainova/extension_manager.h). */
  const BainovaExtensionConfig* extension_config;
  const BainovaExtensionHost* extension_host;
  /* Called before `bainova extension` runs. */
  BainovaCliPrintFn disable_extension_modules;
  BainovaCliOpenRegistryFn open_registry;
  BainovaCliCloseRegistryFn close_registry;
  BainovaCliProviderOptionsFn provider_options;
  BainovaCliParseFloatFn parse_float;
  BainovaCliDecideFn decide;
  BainovaCliTranscribeFn transcribe;
  BainovaCliSpeakFn speak;
  BainovaCliVideoFn video;
  BainovaCliParseFloatFn parse_float_chars;
  /* `PrepareServeProcess`, before `bainova serve` reads its command line. */
  BainovaCliPrintFn prepare_serve_process;
  BainovaCliServeFn serve;
} BainovaCliHost;

/* Runs the command line `args` (program name first) and returns the process
   exit code. Returns 1 after printing an error on an internal failure. */
int32_t bainova_cli_main(const BainovaCliBytes* args, size_t count,
                      const BainovaCliHost* host);

/* Receives what bainova_cli_parse_command read: `status` 0 with the request
   (a BainovaCliTextRequest for `prompt` and `chat`, a BainovaCliBenchRequest for
   `bench`), 1 with the help text, 2 with the parse error. */
typedef void (*BainovaCliParsedFn)(void* context, int32_t status,
                                BainovaCliBytes text, const void* request);

/* Reads the arguments after `command` (`prompt`, `chat` or `bench`) as
   bainova_cli_main does, with the options `provider_options` lists for it from
   `registry`, and calls `parsed` once with `context`. For tests that drive
   the C++ commands from argument lists. Returns false on invalid input or
   an unknown command. */
bool bainova_cli_parse_command(BainovaCliBytes command, const BainovaCliBytes* args,
                            size_t count, BainovaCliRegistry* registry,
                            BainovaCliProviderOptionsFn provider_options,
                            BainovaCliParseFloatFn parse_float, void* context,
                            BainovaCliParsedFn parsed);

#ifdef __cplusplus
}
#endif

#endif /* BAINOVA_CLI_H_ */
