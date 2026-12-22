#ifndef BAINOVA_METRICS_H_
#define BAINOVA_METRICS_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Families and cells are borrowed from their registry and stay valid until
   bainova_metrics_registry_free; free the registry only after every thread has
   stopped using it. */
typedef struct BainovaMetricsRegistry BainovaMetricsRegistry;
typedef struct BainovaMetricsFamily BainovaMetricsFamily;
typedef struct BainovaMetricsCell BainovaMetricsCell;

typedef enum BainovaMetricsKind {
  BAINOVA_METRICS_COUNTER_U64 = 0,
  BAINOVA_METRICS_COUNTER_F64 = 1,
  BAINOVA_METRICS_GAUGE_U64 = 2,
  BAINOVA_METRICS_GAUGE_F64 = 3,
  BAINOVA_METRICS_GAUGE_I64 = 4,
  BAINOVA_METRICS_HISTOGRAM = 5,
} BainovaMetricsKind;

typedef enum BainovaMetricsStatus {
  BAINOVA_METRICS_OK = 0,
  BAINOVA_METRICS_INVALID = 1,
  BAINOVA_METRICS_DUPLICATE = 2,
  BAINOVA_METRICS_CALLBACK = 3,
  BAINOVA_METRICS_INTERNAL = 4,
} BainovaMetricsStatus;

typedef struct BainovaMetricsLabel {
  const uint8_t* name;
  size_t name_len;
  const uint8_t* value;
  size_t value_len;
} BainovaMetricsLabel;

BainovaMetricsRegistry* bainova_metrics_registry_new(void);
void bainova_metrics_registry_free(BainovaMetricsRegistry* registry);

BainovaMetricsStatus bainova_metrics_family_new(
    const BainovaMetricsRegistry* registry, BainovaMetricsKind kind,
    const uint8_t* name, size_t name_len, const uint8_t* help, size_t help_len,
    const double* bounds, size_t bounds_len, const BainovaMetricsFamily** out);

BainovaMetricsStatus bainova_metrics_series_new(const BainovaMetricsFamily* family,
                                          const BainovaMetricsLabel* labels,
                                          size_t labels_len,
                                          const BainovaMetricsCell** out);

void bainova_metrics_family_set_visible(const BainovaMetricsFamily* family,
                                     bool visible);

/* Receives the whole exposition once, as bytes valid during the call; returns
   nonzero to fail the render with BAINOVA_METRICS_CALLBACK. */
typedef int (*BainovaMetricsWriteFn)(void* context, const uint8_t* bytes,
                                  size_t len);
BainovaMetricsStatus bainova_metrics_render(const BainovaMetricsRegistry* registry,
                                      BainovaMetricsWriteFn write, void* context);

void bainova_metrics_u64_add(const BainovaMetricsCell* cell, uint64_t delta);
void bainova_metrics_u64_set(const BainovaMetricsCell* cell, uint64_t value);
void bainova_metrics_u64_max(const BainovaMetricsCell* cell, uint64_t value);
void bainova_metrics_f64_add(const BainovaMetricsCell* cell, double delta);
void bainova_metrics_f64_set(const BainovaMetricsCell* cell, double value);
void bainova_metrics_i64_add(const BainovaMetricsCell* cell, int64_t delta);
void bainova_metrics_i64_set(const BainovaMetricsCell* cell, int64_t value);
void bainova_metrics_histogram_observe(const BainovaMetricsCell* cell, double value);

#ifdef __cplusplus
}
#endif

#endif
