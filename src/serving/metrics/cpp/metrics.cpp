#include "src/serving/metrics/cpp/metrics.hpp"

#include <bainova/metrics.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace bainova::core::metrics {
namespace {

const std::uint8_t* Bytes(std::string_view text) {
  return reinterpret_cast<const std::uint8_t*>(text.data());
}

void Check(BainovaMetricsStatus status, std::string_view what,
           std::string_view name) {
  switch (status) {
    case BAINOVA_METRICS_OK:
      return;
    case BAINOVA_METRICS_INVALID:
      throw std::invalid_argument(std::string(what) +
                                  " is invalid: " + std::string(name));
    case BAINOVA_METRICS_DUPLICATE:
      throw std::invalid_argument(
          std::string(what) + " is already registered: " + std::string(name));
    case BAINOVA_METRICS_CALLBACK:
    case BAINOVA_METRICS_INTERNAL:
      break;
  }
  throw std::logic_error("Rust metrics registry failed internally");
}

BainovaMetricsKind ToC(detail::Kind kind) {
  switch (kind) {
    case detail::Kind::kCounterU64:
      return BAINOVA_METRICS_COUNTER_U64;
    case detail::Kind::kCounterF64:
      return BAINOVA_METRICS_COUNTER_F64;
    case detail::Kind::kGaugeU64:
      return BAINOVA_METRICS_GAUGE_U64;
    case detail::Kind::kGaugeF64:
      return BAINOVA_METRICS_GAUGE_F64;
    case detail::Kind::kGaugeI64:
      return BAINOVA_METRICS_GAUGE_I64;
    case detail::Kind::kHistogram:
      return BAINOVA_METRICS_HISTOGRAM;
  }
  throw std::logic_error("unknown metric kind");
}

}  // namespace

namespace detail {

const BainovaMetricsFamily* AddFamily(const BainovaMetricsRegistry* registry,
                                   Kind kind, std::string_view name,
                                   std::string_view help,
                                   std::span<const double> bounds) {
  const BainovaMetricsFamily* family = nullptr;
  Check(bainova_metrics_family_new(registry, ToC(kind), Bytes(name), name.size(),
                                Bytes(help), help.size(), bounds.data(),
                                bounds.size(), &family),
        "metric family", name);
  return family;
}

const BainovaMetricsCell* AddSeries(const BainovaMetricsFamily* family,
                                 std::string_view family_name,
                                 std::span<const Label> labels) {
  std::vector<BainovaMetricsLabel> raw;
  raw.reserve(labels.size());
  for (const Label& label : labels) {
    raw.push_back({Bytes(label.name), label.name.size(), Bytes(label.value),
                   label.value.size()});
  }
  const BainovaMetricsCell* cell = nullptr;
  const BainovaMetricsStatus status =
      bainova_metrics_series_new(family, raw.data(), raw.size(), &cell);
  if (status != BAINOVA_METRICS_OK) {
    std::string described(family_name);
    described += '{';
    for (const Label& label : labels) {
      if (described.back() != '{')
        described += ',';
      described.append(label.name).append("=\"").append(label.value) += '"';
    }
    described += '}';
    Check(status, "metric series", described);
  }
  return cell;
}

void SetVisible(const BainovaMetricsFamily* family, bool visible) noexcept {
  bainova_metrics_family_set_visible(family, visible);
}

}  // namespace detail

void Counter::Add(std::uint64_t delta) const noexcept {
  bainova_metrics_u64_add(cell_, delta);
}
void Counter::Set(std::uint64_t value) const noexcept {
  bainova_metrics_u64_set(cell_, value);
}
void FloatCounter::Add(double delta) const noexcept {
  bainova_metrics_f64_add(cell_, delta);
}
void MaxCounter::Observe(std::uint64_t value) const noexcept {
  bainova_metrics_u64_max(cell_, value);
}
void UintGauge::Set(std::uint64_t value) const noexcept {
  bainova_metrics_u64_set(cell_, value);
}
void Gauge::Set(double value) const noexcept {
  bainova_metrics_f64_set(cell_, value);
}
void Gauge::Add(double delta) const noexcept {
  bainova_metrics_f64_add(cell_, delta);
}
void IntGauge::Add(std::int64_t delta) const noexcept {
  bainova_metrics_i64_add(cell_, delta);
}
void IntGauge::Set(std::int64_t value) const noexcept {
  bainova_metrics_i64_set(cell_, value);
}
void Histogram::Observe(double value) const noexcept {
  bainova_metrics_histogram_observe(cell_, value);
}

Registry::Registry() : handle_(bainova_metrics_registry_new()) {
  if (!handle_)
    throw std::logic_error("Rust metrics registry failed to allocate");
}

Registry::~Registry() = default;

void Registry::Free::operator()(BainovaMetricsRegistry* registry) const noexcept {
  bainova_metrics_registry_free(registry);
}

std::string Registry::Render() const {
  struct Sink {
    std::string text;
    ffi::CallbackFailure failure;
  } sink;
  const BainovaMetricsStatus status = bainova_metrics_render(
      handle_.get(),
      [](void* context, const std::uint8_t* bytes,
         std::size_t len) noexcept -> int {
        auto& sink = *static_cast<Sink*>(context);
        return sink.failure.Guard(1, [&] {
          sink.text.append(reinterpret_cast<const char*>(bytes), len);
          return 0;
        });
      },
      &sink);
  sink.failure.Rethrow();
  Check(status, "metrics render", {});
  return std::move(sink.text);
}

}  // namespace bainova::core::metrics
