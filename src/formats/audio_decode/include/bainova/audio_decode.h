#ifndef BAINOVA_AUDIO_DECODE_H_
#define BAINOVA_AUDIO_DECODE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust audio decoder and resampler.
   src/formats/audio_decode/cpp/audio.hpp wraps it for C++; see there for the
   meaning of each status. */
typedef enum BainovaAudioStatus {
  BAINOVA_AUDIO_OK = 0,
  BAINOVA_AUDIO_UNRECOGNIZED = 1,
  BAINOVA_AUDIO_MALFORMED_HEADER = 2,
  BAINOVA_AUDIO_UNSUPPORTED_CODEC = 3,
  BAINOVA_AUDIO_UNSUPPORTED_LAYOUT = 4,
  /* Also a resampling rate of 0, or one rate above 64 times the other. */
  BAINOVA_AUDIO_OUT_OF_BOUNDS = 5,
  BAINOVA_AUDIO_NO_AUDIO = 6,
  BAINOVA_AUDIO_TOO_LONG = 7,
  BAINOVA_AUDIO_TRUNCATED = 8,
  BAINOVA_AUDIO_NON_FINITE = 9,
  /* stop returned nonzero. */
  BAINOVA_AUDIO_STOPPED = 10,
  /* A caller bug (null pointer, unknown formats), a failing sink or a decoder
     bug. */
  BAINOVA_AUDIO_INTERNAL = 11,
} BainovaAudioStatus;

/* BainovaAudioLimits.formats: interleaved integer PCM or float32 WAV, read
   strictly. */
#define BAINOVA_AUDIO_FORMATS_PCM_WAV 0u
/* BainovaAudioLimits.formats: every container and codec symphonia decodes. */
#define BAINOVA_AUDIO_FORMATS_ALL 1u

typedef struct BainovaAudioLimits {
  uint32_t formats;
  uint32_t max_channels;
  uint32_t min_sample_rate;
  uint32_t max_sample_rate;
  uint64_t max_seconds;
  /* BAINOVA_AUDIO_FORMATS_PCM_WAV only: the widest integer PCM, 16, 24 or 32. */
  uint32_t max_pcm_bits;
} BainovaAudioLimits;

/* While decoding, frames is the declared length when the container states one
   within the limits (0 otherwise), for reserving. When resampling, it is the
   output length. */
typedef struct BainovaAudioInfo {
  uint32_t sample_rate;
  uint32_t channels;
  uint64_t frames;
} BainovaAudioInfo;

/* Returns nonzero to stop decoding. */
typedef int (*BainovaAudioStopFn)(void* context);
/* Takes the next interleaved samples, valid during the call only; returns
   nonzero if it could not. */
typedef int (*BainovaAudioSinkFn)(void* context, const BainovaAudioInfo* info,
                               const float* samples, size_t len);

/* Decodes bytes and hands the interleaved samples to sink in order, polling
   stop (which may be null) before each packet or block. On an error, the
   samples already handed over are to be discarded. */
BainovaAudioStatus bainova_audio_decode(const uint8_t* bytes, size_t len,
                                  const BainovaAudioLimits* limits,
                                  BainovaAudioStopFn stop, BainovaAudioSinkFn sink,
                                  void* context);

/* Resamples one channel and hands the whole result to sink in one call. */
BainovaAudioStatus bainova_audio_resample(const float* samples, size_t len,
                                    uint32_t from_rate, uint32_t to_rate,
                                    BainovaAudioSinkFn sink, void* context);

#ifdef __cplusplus
}
#endif

#endif /* BAINOVA_AUDIO_DECODE_H_ */
