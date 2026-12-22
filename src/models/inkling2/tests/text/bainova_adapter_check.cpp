// Compile/link check for bainova_adapter.hpp against a Bainova source tree:
//   clang++ -std=c++20 -fsyntax-only -I$BAINOVA -I$BAINOVA/include -I../../src
//   bainova_adapter_check.cpp
#include "src/models/inkling2/text/bainova_adapter.hpp"

int main() {
  bainova::ext::ChatRequest req;
  req.messages.emplace_back(bainova::ext::ChatRole::kUser, "hi");
  (void)inkling2::text::bainova_adapter::ToMessages(req);
  (void)inkling2::text::bainova_adapter::BudgetTags();
  return 0;
}
