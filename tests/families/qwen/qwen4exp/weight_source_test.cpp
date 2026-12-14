#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"

namespace {

void Require(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

void WriteEmptyGguf(const std::filesystem::path& path) {
  std::vector<std::uint8_t> bytes(32, 0);
  const std::uint32_t magic = 0x46554747U;
  const std::uint32_t version = 3U;
  std::memcpy(bytes.data(), &magic, sizeof(magic));
  std::memcpy(bytes.data() + 4, &version, sizeof(version));
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  Require(static_cast<bool>(out), "failed to open temp GGUF for writing");
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  Require(static_cast<bool>(out), "failed to write temp GGUF");
}

struct TempDir {
  std::filesystem::path path;
  TempDir() {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("gufo-qwen4exp-ws-test-" + std::to_string(stamp));
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void CheckPrefetchRanges() {
  using gufo::core::GgmlType;
  using gufo::models::qwen4exp::rocm::DeviceTensor;
  int original, shadow;
  DeviceTensor w;
  Require(w.PrefetchRange(4096, true).bytes == 0, "empty weight");
  w.data = &original;
  for (const auto type : {GgmlType::kQ8_0, GgmlType::kBF16}) {
    w.type = type;
    for (unsigned rows : {1U, 17U, 256U, 2048U}) {
      w.rows = rows;
      for (unsigned cols : {32U, 256U, 512U, 2048U, 8192U}) {
        w.cols = cols;
        for (bool present : {false, true}) {
          w.decode_q4k = present ? &shadow : nullptr;
          for (bool decode : {false, true}) {
            const bool packed = present && decode && cols % 256 == 0;
            const unsigned size = rows * cols / 32 *
                                  (packed                    ? 18U
                                   : type == GgmlType::kQ8_0 ? 34U
                                                             : 64U);
            for (unsigned cap :
                 {0U, 15U, 16U, size - 1, size, size + 1, 1U << 22}) {
              const auto range = w.PrefetchRange(cap, decode);
              Require(range.data == (packed ? &shadow : &original),
                      "wrong prefetch buffer");
              Require(range.bytes % 16 == 0 && range.bytes <= size &&
                          range.bytes <= cap &&
                          range.bytes + 16 > std::min(size, cap),
                      "prefetch must cover only complete uint4 blocks");
            }
          }
        }
      }
    }
  }
}

}  // namespace

int main() {
  CheckPrefetchRanges();
  TempDir temp;
  const auto trunk = temp.path / "trunk.gguf";
  const auto sidecar = temp.path / "sidecar.gguf";
  WriteEmptyGguf(trunk);
  WriteEmptyGguf(sidecar);

  auto source = gufo::ext::qwen::qwen4exp::CreateGgufWeightSource("test");
  std::string error;

  // Identical model_path and mtp_path reuse the trunk mapping.
  Require(source->Open(trunk.string(), trunk.string(), &error), error.c_str());
  const auto r_trunk = source->Regions(false);
  const auto r_mtp = source->Regions(true);
  Require(r_trunk.size() == 1 && r_mtp.size() == 1, "expected 1 mapped region");
  Require(r_trunk[0].data == r_mtp[0].data &&
              r_trunk[0].file_descriptor == r_mtp[0].file_descriptor,
          "same-path MTP should reuse trunk GgufReader mapping");

  // Equivalent non-identical path strings also reuse the trunk mapping.
  const auto dot_trunk = temp.path / "." / "trunk.gguf";
  Require(source->Open(trunk.string(), dot_trunk.string(), &error),
          error.c_str());
  Require(source->Regions(false)[0].data == source->Regions(true)[0].data,
          "equivalent MTP path should reuse trunk GgufReader mapping");

  // Re-opening with a distinct sidecar resets same_file_mtp_.
  Require(source->Open(trunk.string(), sidecar.string(), &error),
          error.c_str());
  Require(source->Regions(false)[0].data != source->Regions(true)[0].data,
          "distinct MTP sidecar must map its own GgufReader");

  // Re-opening without MTP yields empty MTP regions.
  Require(source->Open(trunk.string(), "", &error), error.c_str());
  Require(source->Regions(true).empty(), "empty mtp_path must have no regions");
  return 0;
}
