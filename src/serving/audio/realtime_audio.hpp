#ifndef BAINOVA_SERVER_REALTIME_AUDIO_HPP_
#define BAINOVA_SERVER_REALTIME_AUDIO_HPP_

#include "bainova/ext/asr.hpp"

namespace bainova::server {

// Realtime streams are extension contracts; models implement them.
using LiveTranscription = ext::LiveTranscription;
using VoiceConversation = ext::VoiceConversation;

}  // namespace bainova::server

#endif  // BAINOVA_SERVER_REALTIME_AUDIO_HPP_
