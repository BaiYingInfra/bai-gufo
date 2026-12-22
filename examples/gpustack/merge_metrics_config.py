#!/usr/bin/env python3
"""Add Bainova metrics to the JSON returned by GPUStack /v2/metrics/config."""

import argparse
import json
import sys


# Source names are Prometheus parser family names. Counter families omit
# the _total suffix which appears on the exposed samples.
FAMILIES = {
    "llamacpp:requests_processing": (
        "num_requests_running", "Gauge", "Number of requests being processed."
    ),
    "llamacpp:requests_deferred": (
        "num_requests_waiting", "Gauge", "Number of requests waiting in the queue."
    ),
    "llamacpp:kv_cache_usage_ratio": (
        "kv_cache_usage_ratio", "Gauge", "Fraction of KV-cache capacity in use."
    ),
    "bainova_prompt_tokens": (
        "prompt_tokens", "Counter", "Total logical prompt tokens, including cache hits."
    ),
    "llamacpp:prompt_tokens_cached": (
        "prompt_tokens_cached", "Counter", "Total prompt tokens served from cache."
    ),
    "llamacpp:tokens_predicted": (
        "generation_tokens", "Counter", "Total generated tokens."
    ),
    "bainova_prefix_cache_queries": (
        "prefix_cache_queries", "Counter", "Total prompt tokens queried in the prefix cache."
    ),
    "bainova_prefix_cache_hits": (
        "prefix_cache_hits", "Counter", "Total prompt tokens served from the prefix cache."
    ),
    "llamacpp:spec_decode_num_draft_tokens": (
        "spec_decode_draft_tokens", "Counter", "Total speculative draft tokens."
    ),
    "llamacpp:spec_decode_num_accepted_tokens": (
        "spec_decode_accepted_tokens", "Counter", "Total accepted speculative draft tokens."
    ),
    "bainova_request_preemptions": (
        "request_preemptions", "Counter", "Total engine preemptions."
    ),
    "bainova_request_success": (
        "request_success", "Counter", "Total successful text generation requests."
    ),
    "bainova_request_queue_seconds": (
        "request_queue_time_seconds", "Histogram", "Time spent waiting for admission."
    ),
    "bainova_time_to_first_token_seconds": (
        "time_to_first_token_seconds", "Histogram", "Time to first generated token."
    ),
    "bainova_time_per_output_token_seconds": (
        "time_per_output_token_seconds", "Histogram", "Mean time per output token per request."
    ),
    "bainova_inter_token_latency_seconds": (
        "inter_token_latency_seconds", "Histogram", "Time between successive output tokens."
    ),
    "bainova_e2e_request_latency_seconds": (
        "e2e_request_latency_seconds", "Histogram", "End-to-end request latency."
    ),
    "bainova_request_prefill_time_seconds": (
        "request_prefill_time_seconds", "Histogram", "Time spent in the request's prefill phase."
    ),
    "bainova_request_decode_time_seconds": (
        "request_decode_time_seconds", "Histogram", "Time spent in the request's decode phase."
    ),
    "bainova_request_prompt_tokens": (
        "request_prompt_tokens", "Histogram", "Prompt tokens per request."
    ),
    "bainova_request_generation_tokens": (
        "request_generation_tokens", "Histogram", "Generated tokens per request."
    ),
    "bainova_request_params_n": (
        "request_params_n", "Histogram", "Requested completions per request."
    ),
    "bainova_request_params_max_tokens": (
        "request_params_max_tokens", "Histogram", "Requested maximum output tokens per request."
    ),
}


def merge(config, backend):
    if not backend or backend.strip() != backend:
        raise ValueError("Use the exact non-empty custom backend name.")
    if not isinstance(config, dict):
        raise ValueError("The current GPUStack metrics config must be a JSON object.")
    definitions = config.get("gpustack_metrics")
    runtimes = config.get("runtime_mapping")
    if not isinstance(definitions, dict) or not isinstance(runtimes, dict):
        raise ValueError("Expected GPUStack gpustack_metrics and runtime_mapping objects.")
    if backend in ("vLLM", "SGLang", "MindIE", "VoxBox", "SGLangSMG"):
        raise ValueError(
            f"{backend} is a built-in GPUStack runtime. Use the custom backend name."
        )
    versions = runtimes.setdefault(backend, {})
    if not isinstance(versions, dict):
        raise ValueError(f"Expected runtime_mapping[{backend!r}] to be an object.")
    wildcard = versions.setdefault("*", {})
    if not isinstance(wildcard, dict):
        raise ValueError(f"Expected runtime_mapping[{backend!r}]['*'] to be an object.")

    for native, (suffix, family_type, description) in FAMILIES.items():
        unified = f"gpustack:{suffix}"
        definition = definitions.setdefault(
            unified, {"type": family_type, "description": description}
        )
        if (
            not isinstance(definition, dict)
            or str(definition.get("type")).lower() != family_type.lower()
        ):
            raise ValueError(f"{unified} must be defined as a {family_type}.")
        if native in wildcard and wildcard[native] != unified:
            raise ValueError(
                f"The wildcard mapping for {backend} already assigns {native} "
                f"to {wildcard[native]!r}."
            )
        wildcard[native] = unified
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", default="Bainova-custom", help="Exact backend name (default Bainova-custom)"
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="-",
        type=argparse.FileType("r", encoding="utf-8"),
        help="Current GPUStack metrics config as JSON (default stdin)",
    )
    args = parser.parse_args()
    try:
        config = merge(json.load(args.config), args.backend)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    json.dump(config, sys.stdout, indent=2, ensure_ascii=False)
    print()


if __name__ == "__main__":
    main()
