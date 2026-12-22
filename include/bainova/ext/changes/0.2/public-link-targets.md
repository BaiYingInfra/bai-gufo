# Public link targets

Public CMake contract: `bainova_ext_core` links the implementation behind the public
GGUF, sampling, JSON constraint, dequantization, SHA-256, image and, in HIP builds,
weight upload services, and carries OpenSSL for `sha256.hpp`. `bainova_ext_hip`
carries `ENGINE_ENABLE_HIP`, `hip::host` and the hipCUB and rocPRIM include paths;
it exists only in HIP builds. `bainova_ext_cache` is now available in every build, with
its HIP backing in HIP builds. None adds a Bainova include path, and direct links to
`bainova_core` and `bainova_cache` stay rejected. Additive; executables that carry their
own copies of these implementations can drop them.
