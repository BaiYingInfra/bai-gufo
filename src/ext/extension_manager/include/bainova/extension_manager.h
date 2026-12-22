#ifndef BAINOVA_EXTENSION_MANAGER_H_
#define BAINOVA_EXTENSION_MANAGER_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `bainova extension` and `bainova model` commands,
   which `bainova-cli` (src/cli/dispatch) runs. The crate runs the registry
   download and metadata, SHA-256 and the Hugging Face transfers itself;
   src/ext/extension_host/extension_host.cpp implements the host table for
   what stays C++: console output, the platform facilities, module checks,
   the built-in registry and the model sources. extension_store.cpp reads
   the extension store, and model sources reach the Hugging Face Hub,
   through the exports below. Bytes are borrowed for the call; paths are
   path::u8string(). */

typedef enum BainovaExtensionStatus {
  BAINOVA_EXTENSION_OK = 0,
  /* The message sink has the text. */
  BAINOVA_EXTENSION_REJECTED = 1,
  BAINOVA_EXTENSION_NO_MEMORY = 2,
  /* A callback returned BAINOVA_EXTENSION_HOST_STOPPED. */
  BAINOVA_EXTENSION_STOPPED = 3,
  /* A null pointer or missing callback, or a crate bug; partial results are
     discarded. */
  BAINOVA_EXTENSION_INTERNAL = 4,
} BainovaExtensionStatus;

/* What a host callback returns. */
#define BAINOVA_EXTENSION_HOST_OK 0
/* A std::exception: `message` returns its what(). */
#define BAINOVA_EXTENSION_HOST_FAILED 1
/* The call stopped without a message. */
#define BAINOVA_EXTENSION_HOST_STOPPED 2
/* ask: standard input is not a terminal. */
#define BAINOVA_EXTENSION_HOST_NO_TERMINAL 3

typedef struct BainovaExtensionBytes {
  const uint8_t* data;
  size_t len;
} BainovaExtensionBytes;

typedef void (*BainovaExtensionSink)(void* context, const uint8_t* data,
                                  size_t len);

typedef struct BainovaExtensionConfig {
  BainovaExtensionBytes build_id;             /* HostBuildId() */
  BainovaExtensionBytes api_version;          /* ext::RuntimeApiVersion() */
  BainovaExtensionBytes os_name;              /* platform::HostOsName() */
  BainovaExtensionBytes module_suffix;        /* platform::ModuleFileSuffix() */
  BainovaExtensionBytes user_data_directory;  /* empty when unknown */
  BainovaExtensionBytes builtin_models;       /* BuiltinModelCatalog() */
  BainovaExtensionBytes user_cache_directory; /* empty when unknown */
} BainovaExtensionConfig;

/* One file bainova_model_fetch brings into <store>/blobs/<sha256>. */
typedef struct BainovaModelItem {
  BainovaExtensionBytes repo;
  BainovaExtensionBytes revision;
  BainovaExtensionBytes path;
  BainovaExtensionBytes sha256;
  uint64_t size;
} BainovaModelItem;

/* Every callback takes `context` first. A callback answering through a sink
   calls it, with the sink context that follows it, before returning. */
typedef struct BainovaExtensionHost {
  void* context;
  /* Sends the text of the last BAINOVA_EXTENSION_HOST_FAILED. */
  void (*message)(void*, BainovaExtensionSink, void*);
  /* stream 1 is std::cout, 2 std::cerr. */
  int (*write)(void*, int stream, BainovaExtensionBytes text);
  /* Unless stdin is a terminal, HOST_NO_TERMINAL; else the prompt to
     std::cerr, flushed, and one line of std::cin to the sink. */
  int (*ask)(void*, BainovaExtensionBytes prompt, BainovaExtensionSink, void*);
  /* SetEnv when `name` is unset; a refusal is ignored. */
  int (*set_env)(void*, BainovaExtensionBytes name, BainovaExtensionBytes value);
  int (*canonical)(void*, BainovaExtensionBytes path, BainovaExtensionSink, void*);
  /* Copies a source tree without its top-level .git, keeping symlinks. */
  int (*copy_source)(void*, BainovaExtensionBytes from, BainovaExtensionBytes to);
  /* Creates the store and locks it until the host is destroyed. */
  int (*lock_store)(void*, BainovaExtensionBytes directory);
  /* FindExecutable; the sink gets nothing when not found. */
  int (*find_executable)(void*, BainovaExtensionBytes name, BainovaExtensionSink,
                         void*);
  /* RunInherited: the exit status, or -1 and the error to the sink. */
  int (*run)(void*, BainovaExtensionBytes program, const BainovaExtensionBytes* args,
             size_t count, int32_t* status, BainovaExtensionSink error, void*);
  /* extension_modules::ModuleBuildId of the manifest text. */
  int (*module_build_id)(void*, BainovaExtensionBytes manifest, BainovaExtensionSink,
                         void*);
  /* Each built-in extension in registration order, until `each` returns
     nonzero. */
  int (*builtin_extensions)(void*,
                            int (*each)(void*, BainovaExtensionBytes name,
                                        BainovaExtensionBytes version),
                            void*);
  /* extension_modules::CheckConflicts against the built-ins. */
  int (*check_conflicts_builtin)(void*, BainovaExtensionBytes manifest,
                                 BainovaExtensionBytes ignore);
  /* extension_modules::CheckConflicts against another installed manifest. */
  int (*check_conflicts_installed)(void*, BainovaExtensionBytes manifest,
                                   BainovaExtensionBytes other);
  int (*check_dependencies)(void*, BainovaExtensionBytes manifest,
                            const BainovaExtensionBytes* names, size_t count,
                            BainovaExtensionBytes unavailable);
  /* extension_modules::Verify. */
  int (*verify_module)(void*, BainovaExtensionBytes path);
  /* `bainova model` only; the `bainova extension` callers may leave these null. */
  /* platform::CloneFile; *cloned is 0 when no reflink was made. */
  int (*clone_file)(void*, BainovaExtensionBytes from, BainovaExtensionBytes to,
                    uint8_t* cloned);
  /* ext::ModelSources() in registration order, with the extension of each
     source's provider, until `each` returns nonzero; registers the
     built-in extensions first. */
  int (*model_sources)(void*,
                       int (*each)(void*, BainovaExtensionBytes owner,
                                   BainovaExtensionBytes extension),
                       void*);
  /* Flushes std::cout, then the reference owner's ModelSource::resolve with
     the Hub lambdas over bainova_model_hub_get, as JSON: id, license,
     description, provider, extension, extension_version and components
     (role, option, repo, revision, entry, include, exclude). A missing
     source or resolver fails with "no extension resolves <reference>". */
  int (*resolve_model_source)(void*, BainovaExtensionBytes reference,
                              BainovaExtensionSink json, void*);
  /* fs::space(path).available. */
  int (*available_space)(void*, BainovaExtensionBytes path, uint64_t* bytes);
} BainovaExtensionHost;

typedef struct BainovaExtensionInstalled {
  BainovaExtensionBytes name;
  BainovaExtensionBytes version;
  BainovaExtensionBytes kind;
  BainovaExtensionBytes location;
  BainovaExtensionBytes revision;
  BainovaExtensionBytes digest;
  uint8_t replace_builtin;
} BainovaExtensionInstalled;

/* The store directory, then each installed extension; `directory` is called
   before installed.json is read. A callback returning nonzero stops the read
   with STOPPED. */
BainovaExtensionStatus bainova_extension_store_read(
    const BainovaExtensionConfig* config,
    int (*directory)(void*, BainovaExtensionBytes path),
    int (*entry)(void*, const BainovaExtensionInstalled*),
    BainovaExtensionSink message, void* context);

/* The body of a GET of a Hugging Face Hub `url`, at most `limit` bytes, to
   `body`: HF_TOKEN (else the saved token) goes only to the first request's
   scheme, host and port. REJECTED with "cannot read <url>: <reason>" to
   `message`. */
BainovaExtensionStatus bainova_model_hub_get(const BainovaExtensionConfig* config,
                                       BainovaExtensionBytes url, uint64_t limit,
                                       BainovaExtensionSink body,
                                       BainovaExtensionSink message,
                                       void* context);

/* HF_ENDPOINT, else https://huggingface.co, without trailing slashes. */
BainovaExtensionStatus bainova_model_hub_endpoint(BainovaExtensionSink sink,
                                            void* context);

/* `path` with every byte but RFC 3986 unreserved ones and '/' as %XX. */
BainovaExtensionStatus bainova_model_hub_escape(BainovaExtensionBytes path,
                                          BainovaExtensionSink sink,
                                          void* context);

/* The download `bainova model install` runs: every item into
   <store>/blobs/<sha256> in `chunk_bytes` ranges over `connections`
   connections, resuming from <store>/downloads. The host's write,
   available_space and clone_file are called. REJECTED with the error text
   to `message`. */
BainovaExtensionStatus bainova_model_fetch(const BainovaModelItem* items, size_t count,
                                     BainovaExtensionBytes store,
                                     uint32_t connections, uint64_t chunk_bytes,
                                     const BainovaExtensionConfig* config,
                                     const BainovaExtensionHost* host,
                                     BainovaExtensionSink message, void* context);

#ifdef __cplusplus
}
#endif

#endif /* BAINOVA_EXTENSION_MANAGER_H_ */
