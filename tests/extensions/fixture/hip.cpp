#include "bainova/ext/generated/alpha_constants.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <bainova/ext/experimental/admission_query.hpp>
#include <bainova/ext/experimental/dispatch_telemetry.hpp>
#include <bainova/ext/experimental/gemv_dispatcher.hpp>
#include <bainova/ext/experimental/ggml_dequant.hpp>
#include <bainova/ext/experimental/ggml_gemm.hpp>
#include <bainova/ext/experimental/heap_placement.hpp>
#include <bainova/ext/experimental/hip_graph_decode_executor.hpp>
#include <bainova/ext/experimental/hip_utils.hpp>
#include <bainova/ext/experimental/hipblaslt_plan_database.hpp>
#include <bainova/ext/experimental/host_allocations.hpp>
#include <bainova/ext/experimental/managed_alloc.hpp>
#include <bainova/ext/experimental/snapshot_transfer.hpp>
#include <bainova/ext/experimental/weight_upload.hpp>
#include <bainova/ext/snapshot_copy.hpp>
#include <bainova/ext/transfer_pool.hpp>
#endif

// This symbol and registration function must be absent from a CPU executable.
int CreateUnavailableHipProvider() {
  return 7;
}
void alpha_hip_register(bainova::ext::Registry& registry) {
  if (CreateUnavailableHipProvider() == 7) {
    registry.AddProvider(
        bainova::ext::generated::extension_alpha::kProvider_alpha_hip);
  }
}
