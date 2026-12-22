#ifndef BAINOVA_SERVER_AUDIO_ASR_API_HPP_
#define BAINOVA_SERVER_AUDIO_ASR_API_HPP_

#include <string_view>

#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/asr_service.hpp"

namespace bainova::server {

inline constexpr std::string_view kAudioAsrApiSchema = "bainova.audio-asr-api.v1";

[[nodiscard]] bool IsAudioAsrApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleAudioAsrApiRequest(const HttpRequest& request,
                                                    AsrService& service);

}  // namespace bainova::server

#endif  // BAINOVA_SERVER_AUDIO_ASR_API_HPP_
