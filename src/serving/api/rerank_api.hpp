#ifndef BAINOVA_SERVER_RERANK_API_HPP_
#define BAINOVA_SERVER_RERANK_API_HPP_

#include <string_view>

#include "src/serving/api/api_routes.hpp"
#include "src/serving/embed/rerank_service.hpp"

namespace bainova::server {

inline constexpr std::string_view kRerankApiSchema = "bainova.rerank-api.v1";

[[nodiscard]] bool IsRerankApiPath(std::string_view path) noexcept;

/// `POST /v1/rerank`, `/v1/reranking` and `/rerank`, in llama.cpp's Jina form
/// (`query` and `documents`) and its TEI form (`query` and `texts`).
[[nodiscard]] HttpResponse HandleRerankApiRequest(const HttpRequest& request,
                                                  RerankService& service);

}  // namespace bainova::server

#endif  // BAINOVA_SERVER_RERANK_API_HPP_
