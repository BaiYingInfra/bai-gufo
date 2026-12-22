// A frozen copy of the C++ speech handler (src/serving/api/audio_tts_api.cpp
// before the Rust decoder), which speech_request_test compares against.
// Remove it once expected-result tests replace the comparison.
#ifndef BAINOVA_TESTS_CLI_AUDIO_TTS_API_REFERENCE_HPP_
#define BAINOVA_TESTS_CLI_AUDIO_TTS_API_REFERENCE_HPP_

#include "src/serving/api/audio_tts_api.hpp"

namespace bainova::server::audio_tts_api_reference {

[[nodiscard]] HttpResponse HandleAudioTtsApiRequest(const HttpRequest& request,
                                                    TtsService& service);
[[nodiscard]] HttpResponse ValidateAudioTtsRequest(const HttpRequest& request,
                                                   TtsService& service);

}  // namespace bainova::server::audio_tts_api_reference

#endif  // BAINOVA_TESTS_CLI_AUDIO_TTS_API_REFERENCE_HPP_
