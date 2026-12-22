// A frozen copy of the C++ sdapi handler (src/serving/api/sdapi.cpp before the
// Rust decoder), which image_request_test compares against. Remove it once
// expected-result tests replace the comparison.
#ifndef BAINOVA_TESTS_CLI_SDAPI_REFERENCE_HPP_
#define BAINOVA_TESTS_CLI_SDAPI_REFERENCE_HPP_

#include "src/serving/api/sdapi.hpp"

namespace bainova::server::sdapi_reference {

[[nodiscard]] HttpResponse HandleSdapiRequest(const HttpRequest& request,
                                              ImageService& service);
[[nodiscard]] HttpResponse HandleImageLorasRequest(const HttpRequest& request,
                                                   const ImageService& service);

}  // namespace bainova::server::sdapi_reference

#endif  // BAINOVA_TESTS_CLI_SDAPI_REFERENCE_HPP_
