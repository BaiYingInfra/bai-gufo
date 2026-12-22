// A frozen copy of the C++ OpenAI image handler (src/serving/api/image_api.cpp
// before the Rust decoder), which image_request_test compares against.
// Remove it once expected-result tests replace the comparison.
#ifndef BAINOVA_TESTS_CLI_IMAGE_API_REFERENCE_HPP_
#define BAINOVA_TESTS_CLI_IMAGE_API_REFERENCE_HPP_

#include "src/serving/api/image_api.hpp"

namespace bainova::server::image_api_reference {

[[nodiscard]] HttpResponse HandleImageApiRequest(const HttpRequest& request,
                                                 ImageService& service);

}  // namespace bainova::server::image_api_reference

#endif  // BAINOVA_TESTS_CLI_IMAGE_API_REFERENCE_HPP_
