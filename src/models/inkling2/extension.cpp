#include <bainova/ext/registry.hpp>
#include <bainova/ext/text.hpp>

#include "src/models/inkling2/stream_dialect.hpp"

void inkling2_register(bainova::ext::Registry&) {
  // The model's tool-call dialect as the runner streams it (grammar + parser);
  // runners select it by id.
  bainova::ext::RegisterToolDialect(
      bainova::models::inkling2::MakeStreamToolDialect());
}
