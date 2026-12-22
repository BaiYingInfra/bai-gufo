#ifndef BAINOVA_MODELS_QWEN3_TTS_AUDIO_HPP_
#define BAINOVA_MODELS_QWEN3_TTS_AUDIO_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/tts.hpp"

namespace bainova::models::qwen3_tts {

using AudioBuffer = ext::TtsAudioBuffer;

[[nodiscard]] bool DecodeWav(std::span<const std::byte> bytes,
                             AudioBuffer* output, std::string* error = nullptr);

[[nodiscard]] std::vector<float> ResampleMono(const AudioBuffer& audio,
                                              std::uint32_t output_sample_rate);

}  // namespace bainova::models::qwen3_tts

#endif  // BAINOVA_MODELS_QWEN3_TTS_AUDIO_HPP_
