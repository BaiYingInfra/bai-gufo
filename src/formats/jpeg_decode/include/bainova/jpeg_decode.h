#ifndef BAINOVA_JPEG_DECODE_H_
#define BAINOVA_JPEG_DECODE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum BainovaJpegStatus {
  BAINOVA_JPEG_OK = 0,
  /* The bytes are not a valid, complete JPEG with 1, 3 or 4 components and
     8-bit samples. */
  BAINOVA_JPEG_INVALID = 1,
  /* A caller bug (null pointer, wrong output length) or a decoder bug. */
  BAINOVA_JPEG_INTERNAL = 2,
} BainovaJpegStatus;

typedef struct BainovaJpegInfo {
  uint32_t width;
  uint32_t height;
  /* The EXIF orientation, 1 to 8, from the first APP1 Exif segment before
     the first scan; 1 when it is absent or malformed. */
  uint32_t orientation;
} BainovaJpegInfo;

typedef struct BainovaJpegDecoder BainovaJpegDecoder;

/* Reads the headers up to the first scan. On BAINOVA_JPEG_OK, *decoder receives
   a decoder that reads the bytes until bainova_jpeg_close, so they must stay
   unchanged until then; otherwise *decoder is null. */
BainovaJpegStatus bainova_jpeg_open(const uint8_t* bytes, size_t len,
                              BainovaJpegDecoder** decoder, BainovaJpegInfo* out);

/* Decodes the opened image into packed RGB8, before orientation. Gray is
   replicated; Adobe CMYK and YCCK are read as inverted CMYK and multiplied by
   K, as Pillow converts them; ICC profiles are ignored. rgb_len must be
   3 * width * height, and rgb must not overlap the JPEG bytes. A decoder
   decodes once; a second call returns BAINOVA_JPEG_INTERNAL. The output is
   unspecified unless the result is BAINOVA_JPEG_OK. */
BainovaJpegStatus bainova_jpeg_decode_rgb8(BainovaJpegDecoder* decoder, uint8_t* rgb,
                                     size_t rgb_len);

/* Releases a decoder from bainova_jpeg_open. A null decoder is ignored. */
void bainova_jpeg_close(BainovaJpegDecoder* decoder);

#ifdef __cplusplus
}
#endif

#endif
