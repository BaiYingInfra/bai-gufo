#ifndef BAINOVA_VIDEO_JOBS_H
#define BAINOVA_VIDEO_JOBS_H

/* The MiniMax H3 video job service: admission, the queue and its one
 * worker, job statuses, cancellation and deletion, TTL expiry, restart
 * recovery and the job directories. The host keeps the model: it runs the
 * generation and answers the provider's questions through
 * BainovaVideoJobsHost, and owns each job's prompt and parameters as an
 * opaque payload. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BainovaVideoJobs BainovaVideoJobs;

typedef struct BainovaVideoJobsBytes {
  const uint8_t* data;
  size_t len;
} BainovaVideoJobsBytes;

typedef enum BainovaVideoJobStatus {
  BAINOVA_VIDEO_JOB_QUEUED = 0,
  BAINOVA_VIDEO_JOB_IN_PROGRESS = 1,
  BAINOVA_VIDEO_JOB_COMPLETED = 2,
  BAINOVA_VIDEO_JOB_FAILED = 3,
  BAINOVA_VIDEO_JOB_CANCELLED = 4,
} BainovaVideoJobStatus;

typedef enum BainovaVideoJobResult {
  BAINOVA_VIDEO_JOB_OK = 0,
  BAINOVA_VIDEO_JOB_INVALID = 1,
  BAINOVA_VIDEO_JOB_QUEUE_FULL = 2,
  BAINOVA_VIDEO_JOB_NOT_FOUND = 3,
  BAINOVA_VIDEO_JOB_NOT_READY = 4,
  BAINOVA_VIDEO_JOB_IO_ERROR = 5,
  /* A bug or memory exhaustion in the service; no error text. */
  BAINOVA_VIDEO_JOB_INTERNAL = 6,
} BainovaVideoJobResult;

/* The provider's answer about a requested duration. */
typedef enum BainovaVideoJobDuration {
  BAINOVA_VIDEO_JOB_DURATION_KNOWN = 0,
  BAINOVA_VIDEO_JOB_DURATION_UNKNOWN = 1,
  /* The provider failed: nothing that depends on the answer changes. */
  BAINOVA_VIDEO_JOB_DURATION_FAILED = 2,
} BainovaVideoJobDuration;

typedef enum BainovaVideoJobLogLevel {
  BAINOVA_VIDEO_JOB_LOG_INFO = 0,
  BAINOVA_VIDEO_JOB_LOG_ERROR = 1,
} BainovaVideoJobLogLevel;

/* A job as the API reports it; borrowed for the callback. */
typedef struct BainovaVideoJobSnapshot {
  BainovaVideoJobsBytes id;
  BainovaVideoJobStatus status;
  int32_t progress;
  int64_t created_at;
  int64_t completed_at;
  int64_t expires_at;
  BainovaVideoJobsBytes model;
  BainovaVideoJobsBytes size;
  BainovaVideoJobsBytes seconds;
  BainovaVideoJobsBytes output_format;
  BainovaVideoJobsBytes error_code;
  BainovaVideoJobsBytes error_message;
  BainovaVideoJobsBytes first_frame_sha256;
  BainovaVideoJobsBytes last_frame_sha256;
} BainovaVideoJobSnapshot;

typedef void (*BainovaVideoJobsBytesFn)(void* context, const uint8_t* data,
                                     size_t len);
typedef void (*BainovaVideoJobSnapshotFn)(void* context,
                                       const BainovaVideoJobSnapshot* job);
/* A completed job's output: its path (native bytes on POSIX, UTF-8 on
 * Windows), media type and size. */
typedef void (*BainovaVideoJobContentFn)(void* context, BainovaVideoJobsBytes path,
                                      BainovaVideoJobsBytes media_type,
                                      uint64_t bytes);

/* The generation parameters admission checks against the requested output,
 * read from the host's parameters. */
typedef struct BainovaVideoJobParameters {
  BainovaVideoJobsBytes preset;
  int32_t frames;
  int32_t evaluations;
  int32_t internal_width;
  int32_t internal_height;
  int32_t output_width;
  int32_t output_height;
  bool mux;
  bool decode_audio;
  size_t selected_frames;
  /* The first selected frame; read only when `selected_frames` > 0. */
  int32_t first_selected_frame;
} BainovaVideoJobParameters;

typedef struct BainovaVideoJobRequest {
  BainovaVideoJobsBytes model;
  BainovaVideoJobsBytes size;
  BainovaVideoJobsBytes seconds;
  BainovaVideoJobsBytes output_format;
  BainovaVideoJobParameters parameters;
  uint64_t seed;
  /* Uploaded keyframe bytes, staged in the job directory; empty: none. */
  BainovaVideoJobsBytes first_frame;
  BainovaVideoJobsBytes last_frame;
  /* The host's own checks passed: a prompt without NUL bytes, parameters
   * the provider accepts. */
  bool accepted;
  /* The host's job: prompt and parameters. The service owns it from the
   * call on, whatever the call returns, and gives it back through
   * BainovaVideoJobsHost.release. */
  void* payload;
} BainovaVideoJobRequest;

/* Where a generation writes; valid during BainovaVideoJobsHost.generate. Paths
 * are bytes as for BainovaVideoJobContentFn; an empty path is none. */
typedef struct BainovaVideoJobGeneration {
  BainovaVideoJobsBytes output_path;
  BainovaVideoJobsBytes frames_directory;
  BainovaVideoJobsBytes first_frame_path;
  BainovaVideoJobsBytes last_frame_path;
  /* Reports the progress of `phase`, and whether the job was cancelled;
   * call them with `job`, on any thread, while `generate` runs. */
  void (*progress)(const void* job, const uint8_t* phase, size_t phase_len,
                   int32_t completed, int32_t total);
  bool (*cancelled)(const void* job);
  const void* job;
} BainovaVideoJobGeneration;

/* The host's side. Callbacks run on the calling thread or on the service's
 * worker, so they must be thread-safe; they must not call back into the
 * service. A callback that fails (returns false or FAILED) ends the call
 * that needed it without effect; on the worker it fails the job. */
typedef struct BainovaVideoJobsHost {
  void* context;
  /* Seconds since the Unix epoch; false when the clock failed. During a
   * call, a failed clock leaves the call without effect. */
  bool (*now)(void* context, int64_t* now);
  /* Writes a new job ID through `write`. */
  bool (*new_id)(void* context, BainovaVideoJobsBytesFn write, void* write_ctx);
  /* The frames a requested duration generates, in `frames` when KNOWN. */
  BainovaVideoJobDuration (*duration_frames)(void* context, const uint8_t* seconds,
                                          size_t seconds_len, int32_t* frames);
  /* Writes the job's parameters report (parameters.json). */
  bool (*parameters_json)(void* context, void* payload,
                          BainovaVideoJobsBytesFn write, void* write_ctx);
  /* Generates the job's output; on success writes its telemetry JSON
   * through `telemetry` (a job whose telemetry does not arrive fails as if
   * it could not be stored), on failure an error through `set_error`. The
   * prompt is not needed after the call. */
  bool (*generate)(void* context, void* payload,
                   const BainovaVideoJobGeneration* generation,
                   BainovaVideoJobsBytesFn telemetry, void* telemetry_ctx,
                   BainovaVideoJobsBytesFn set_error, void* error_ctx);
  /* Wipes the job's prompt and frees it. */
  void (*release)(void* context, void* payload);
  /* `memory`: append the process memory status. */
  void (*log)(void* context, BainovaVideoJobLogLevel level, const uint8_t* text,
              size_t len, bool memory);
} BainovaVideoJobsHost;

typedef struct BainovaVideoJobsOptions {
  /* The job storage directory, bytes as for BainovaVideoJobContentFn. */
  BainovaVideoJobsBytes storage_root;
  size_t queue_capacity;
  int64_t artifact_ttl_seconds;
} BainovaVideoJobsOptions;

/* Whether `name` is a MiniMax H3 model name (minimax-h3 or a preset). */
bool bainova_video_jobs_known_model(const uint8_t* name, size_t len);

/* Creates the storage directory, recovers the completed jobs in it and
 * starts the worker. Null on failure, with an error through `set_error`
 * (none for an internal failure). The host and its context must outlive
 * the service. */
BainovaVideoJobs* bainova_video_jobs_new(const BainovaVideoJobsOptions* options,
                                   const BainovaVideoJobsHost* host,
                                   BainovaVideoJobsBytesFn set_error,
                                   void* error_ctx);
/* Cancels the running job, drops the queued ones and waits for the worker.
 */
void bainova_video_jobs_free(BainovaVideoJobs* jobs);

/* Admits a job. OK reports it through `on_job`; otherwise an error comes
 * through `set_error`. */
BainovaVideoJobResult bainova_video_jobs_create(BainovaVideoJobs* jobs,
                                          const BainovaVideoJobRequest* request,
                                          BainovaVideoJobSnapshotFn on_job,
                                          void* job_ctx,
                                          BainovaVideoJobsBytesFn set_error,
                                          void* error_ctx);
BainovaVideoJobResult bainova_video_jobs_get(BainovaVideoJobs* jobs, const uint8_t* id,
                                       size_t id_len,
                                       BainovaVideoJobSnapshotFn on_job,
                                       void* job_ctx,
                                       BainovaVideoJobsBytesFn set_error,
                                       void* error_ctx);
BainovaVideoJobResult bainova_video_jobs_content(BainovaVideoJobs* jobs,
                                           const uint8_t* id, size_t id_len,
                                           BainovaVideoJobContentFn on_content,
                                           void* content_ctx,
                                           BainovaVideoJobsBytesFn set_error,
                                           void* error_ctx);
/* Deletes a job, cancelling it when it runs; OK reports it as it was. */
BainovaVideoJobResult bainova_video_jobs_delete(BainovaVideoJobs* jobs,
                                          const uint8_t* id, size_t id_len,
                                          BainovaVideoJobSnapshotFn on_job,
                                          void* job_ctx,
                                          BainovaVideoJobsBytesFn set_error,
                                          void* error_ctx);

#ifdef __cplusplus
}
#endif

#endif  // BAINOVA_VIDEO_JOBS_H
