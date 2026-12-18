#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

void Require(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

void WriteGguf(const std::filesystem::path& path,
               const std::vector<std::uint8_t>& bytes) {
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
  int original;
  DeviceTensor w;
  Require(w.PrefetchRange(4096).bytes == 0, "empty weight");
  w.data = &original;
  for (const auto type :
       {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32}) {
    w.type = type;
    for (unsigned rows : {1U, 17U, 256U, 2048U}) {
      w.rows = rows;
      for (unsigned cols : {32U, 256U, 512U, 2048U, 8192U}) {
        w.cols = cols;
        const unsigned size =
            type == GgmlType::kQ8_0
                ? rows * cols / 32 * 34U
                : rows * cols * (type == GgmlType::kF32 ? 4U : 2U);
        for (unsigned cap :
             {0U, 15U, 16U, size - 1, size, size + 1, 1U << 22}) {
          const auto range = w.PrefetchRange(cap);
          Require(range.data == &original, "wrong prefetch buffer");
          Require(range.bytes % 16 == 0 && range.bytes <= size &&
                      range.bytes <= cap &&
                      range.bytes + 16 > std::min(size, cap),
                  "prefetch must cover only complete uint4 blocks");
        }
      }
    }
  }
}

}  // namespace

int main() {
  CheckPrefetchRanges();
  namespace q = gufo::models::qwen4exp;
  TempDir temp;
  const auto trunk = temp.path / "trunk.gguf";
  bool unreadable = false;
  Require(
      q::HadamardFoldedOrUnreadable(trunk.string(), unreadable) && unreadable,
      "missing base must refuse text LoRA");
  for (const char* key : {"general.version", "prism.hadamard.version",
                          "prism.hadamard.gdn_v_grouped"}) {
    gufo::test_fixture::GgufBuilder builder;
    builder.AddMetadataUint32(key, 1);
    const auto bytes = builder.Build();
    auto reader =
        gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size());
    const bool marked = std::string_view(key) != "general.version";
    Require(reader && q::HasHadamardMetadata(*reader) == marked, key);
    WriteGguf(trunk, bytes);
    Require(
        q::HadamardFoldedOrUnreadable(trunk.string(), unreadable) == marked &&
            !unreadable,
        key);
  }

  const auto sidecar = temp.path / "sidecar.gguf";
  const auto empty = gufo::test_fixture::GgufBuilder().Build(0);
  WriteGguf(trunk, empty);
  WriteGguf(sidecar, empty);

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
