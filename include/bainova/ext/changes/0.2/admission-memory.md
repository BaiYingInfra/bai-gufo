# Admission memory

Publish `include/bainova/ext/experimental/admission_query.hpp`, forwarding
`src/core/hip/admission_query.hpp`:
- `bainova::hip::QueryAdmissionMemory()` returns an optional `bainova::hip::AdmissionMemory`,
  whose `free_bytes` is what a `TextRunnerResourceClaim::state_capacity_bytes` may
  count on. On Linux and on discrete GPUs it equals `hipMemGetInfo`'s figure.
- `bainova::hip::LogStateCapacity()` reports one such check.

The closure also publishes `bainova::hip::AdmissionFreeBytes`,
`bainova::hip::DxgiNodeFromMask` and `bainova::hip::kAdmissionHostMarginBytes`
(`src/core/hip/admission_memory.hpp`), and `bainova::platform::GpuLocalBudget` and
`bainova::platform::QueryGpuLocalBudget` (`src/core/platform/gpu_budget.hpp`). Additive.
