#ifndef BAINOVA_CORE_JSON_SCHEMA_CALL_HPP_
#define BAINOVA_CORE_JSON_SCHEMA_CALL_HPP_

#include <bainova/json_schema.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/constraint/json_schema_lexeme.hpp"

namespace bainova::sampling::detail {

// One call into the Rust JSON Schema compiler (include/bainova/json_schema.h):
// the context of its callbacks, and the exceptions its status stands for.
struct JsonSchemaCall {
  core::ffi::CallbackFailure failure;
  std::string reason;
  std::vector<std::string> outputs;

  static void Reason(void* context, const std::uint8_t* data,
                     std::size_t len) noexcept {
    auto& call = *static_cast<JsonSchemaCall*>(context);
    call.failure.Guard(
        [&] { call.reason.assign(reinterpret_cast<const char*>(data), len); });
  }
  static void Output(void* context, const std::uint8_t* data,
                     std::size_t len) noexcept {
    auto& call = *static_cast<JsonSchemaCall*>(context);
    call.failure.Guard([&] {
      call.outputs.emplace_back(reinterpret_cast<const char*>(data), len);
    });
  }
  void Check(BainovaJsonSchemaStatus status) const {
    failure.Rethrow();
    switch (status) {
      case BAINOVA_JSON_SCHEMA_COMPLETE:
        return;
      case BAINOVA_JSON_SCHEMA_REJECTED:
        throw std::invalid_argument("JSON Schema: " + reason);
      case BAINOVA_JSON_SCHEMA_EMPTY:
        throw JsonSchemaEmpty("JSON Schema: " + reason);
      case BAINOVA_JSON_SCHEMA_NO_MEMORY:
        throw std::bad_alloc();
      case BAINOVA_JSON_SCHEMA_STOPPED:
      case BAINOVA_JSON_SCHEMA_INTERNAL:
        break;
    }
    throw std::logic_error("JSON Schema compiler failed");
  }
};

// Values borrow strings from the schema and any serialized numbers from
// this object. String lengths need only the numeric value.
template<std::size_t N, bool EncodeNumbers = true>
class JsonSchemaKeywords {
public:
  JsonSchemaKeywords(const json::Value& schema,
                     const std::array<const char*, N>& keys) {
    for (std::size_t i = 0; i < N; ++i)
      Set(i, schema.find(keys[i]));
  }
  explicit JsonSchemaKeywords(const std::array<const json::Value*, N>& values) {
    for (std::size_t i = 0; i < N; ++i)
      Set(i, values[i]);
  }
  JsonSchemaKeywords(const JsonSchemaKeywords&) = delete;
  JsonSchemaKeywords& operator=(const JsonSchemaKeywords&) = delete;
  const BainovaJsonSchemaValue* data() const { return values_.data(); }

private:
  void Set(std::size_t i, const json::Value* value) {
    auto& out = values_[i];
    out = {BAINOVA_JSON_SCHEMA_ABSENT, 0.0, nullptr, 0};
    if (!value)
      return;
    if (value->is_number()) {
      out.kind = BAINOVA_JSON_SCHEMA_NUMBER;
      out.number = value->as_double();
      if constexpr (EncodeNumbers) {
        if (std::isfinite(out.number))
          numbers_[i] = value->dump();
        out.text = reinterpret_cast<const std::uint8_t*>(numbers_[i].data());
        out.len = numbers_[i].size();
      }
    } else if (value->is_string()) {
      out.kind = BAINOVA_JSON_SCHEMA_STRING;
      out.text = reinterpret_cast<const std::uint8_t*>(value->str().data());
      out.len = value->str().size();
    } else {
      out.kind = BAINOVA_JSON_SCHEMA_OTHER;
    }
  }
  std::array<std::string, EncodeNumbers ? N : 0> numbers_;
  std::array<BainovaJsonSchemaValue, N> values_{};
};

}  // namespace bainova::sampling::detail
#endif
