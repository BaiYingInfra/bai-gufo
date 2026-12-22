#ifndef BAINOVA_SERVER_AUDIO_TTS_API_HPP_
#define BAINOVA_SERVER_AUDIO_TTS_API_HPP_

#include <string_view>

#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/tts_service.hpp"

namespace bainova::server {

inline constexpr std::string_view kAudioTtsApiSchema = "bainova.audio-tts-api.v1";

[[nodiscard]] bool IsAudioTtsApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleAudioTtsApiRequest(const HttpRequest& request,
                                                    TtsService& service);
[[nodiscard]] HttpResponse ValidateAudioTtsRequest(const HttpRequest& request,
                                                   TtsService& service);

}  // namespace bainova::server

#endif  // BAINOVA_SERVER_AUDIO_TTS_API_HPP_
