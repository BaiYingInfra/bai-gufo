#ifndef BAINOVA_MODELS_QWEN3_ASR_TRANSCRIPTION_HPP_
#define BAINOVA_MODELS_QWEN3_ASR_TRANSCRIPTION_HPP_

#include "src/ext/asr.hpp"

namespace bainova::models::qwen3_asr {

using TranscriptionRequest = ext::TranscriptionRequest;
using TranscriptionTimings = ext::TranscriptionTimings;
using TranscriptionResult = ext::TranscriptionResult;
using CancellationCheck = ext::CancellationCheck;

}  // namespace bainova::models::qwen3_asr

#endif  // BAINOVA_MODELS_QWEN3_ASR_TRANSCRIPTION_HPP_
