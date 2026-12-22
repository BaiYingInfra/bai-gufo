#ifndef BAINOVA_SERVER_EMBEDDINGS_API_HPP_
#define BAINOVA_SERVER_EMBEDDINGS_API_HPP_

#include <string_view>

#include "src/serving/api/api_routes.hpp"
#include "src/serving/embed/embedding_service.hpp"

namespace bainova::server {

inline constexpr std::string_view kEmbeddingsApiSchema =
    "bainova.embeddings-api.v1";

[[nodiscard]] bool IsEmbeddingsApiPath(std::string_view path) noexcept;

/// OpenAI-compatible `POST /v1/embeddings`.
[[nodiscard]] HttpResponse HandleEmbeddingsApiRequest(
    const HttpRequest& request, EmbeddingService& service);

}  // namespace bainova::server

#endif  // BAINOVA_SERVER_EMBEDDINGS_API_HPP_
