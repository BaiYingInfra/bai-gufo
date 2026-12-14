"""Replay the 32K Gufo cache test on Linux with a fresh cache per run."""
import argparse
import json
import os
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def make_record(idx: int) -> str:
    hosts = ["node-01", "node-02", "node-03", "node-04"]
    regions = ["us-east", "eu-west", "ap-east", "us-west"]
    return (
        f"REC-{idx:05d} | host={hosts[idx % 4]} | reg={regions[idx % 4]} "
        f"| lat={(10.0 + (idx * 7) % 85) / 1.0:.1f}ms | ok\n"
    )


def build_synthetic_prompt(n_records: int, salt: str, needle: tuple[int, str] | None = None) -> str:
    lines = [f"[BENCHMARK SESSION {salt}]\n"]
    for i in range(n_records):
        if needle is not None and i == needle[0]:
            lines.append(needle[1] + "\n")
        else:
            lines.append(make_record(i))
    if needle is not None:
        lines.append(
            "\nQuestion: What is the exact access_code mentioned in the SPECIAL AUDIT NOTICE above? "
            "Reply with only the access_code, nothing else."
        )
    else:
        lines.append(
            "\nSummarize the operational telemetry trends across the regions and hosts above in a concise technical report."
        )
    return "".join(lines)


def http_get_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 300.0) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        if http_get_ok(url, timeout=2.0):
            return round(time.perf_counter() - t0, 2)
        time.sleep(0.3)
    raise TimeoutError(f"Server on port {port} not ready after {timeout}s")


def stop_server(proc: subprocess.Popen | None):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    # Give GPU GTT time to release
    time.sleep(3.0)


def chat_stream(
    port: int,
    messages: list[dict],
    max_tokens: int,
    think: bool = False,
    timeout: float = 3600.0,
    engine: str = "llama",
) -> dict:
    body: dict = {
        "model": "qwen4-35b-a3b",
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "messages": messages,
    }
    if engine == "gufo":
        body["reasoning_effort"] = "high" if think else "off"
    elif not think:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        body["chat_template_kwargs"] = {"enable_thinking": True}

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = None
    timings = None
    err = None
    pieces = 0
    finish_reason = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    j = json.loads(d)
                except ValueError:
                    continue
                if j.get("error"):
                    err = str(j["error"])[:300]
                for ch in j.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    dl = ch.get("delta") or {}
                    c = dl.get("content") or ""
                    rc = dl.get("reasoning_content") or ""
                    if c or rc:
                        if first is None:
                            first = time.perf_counter() - t0
                        pieces += 1
                        if c:
                            content_parts.append(c)
                        if rc:
                            reasoning_parts.append(rc)
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("timings"):
                    timings = j["timings"]
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {e.read()[:300]!r}"
    except Exception as e:
        err = repr(e)[:300]
    total = time.perf_counter() - t0

    u = usage or {}
    t = timings or {}
    gen = u.get("completion_tokens") or t.get("predicted_n") or pieces
    prompt_tokens = u.get("prompt_tokens")
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = t.get("cache_n")
    prompt_n = t.get("prompt_n")
    prompt_ms = t.get("prompt_ms")
    predicted_n = t.get("predicted_n")
    predicted_ms = t.get("predicted_ms")

    prompt_tps = t.get("prompt_per_second")
    if prompt_tps is None and prompt_n and prompt_ms and prompt_ms > 0:
        prompt_tps = prompt_n / (prompt_ms / 1000.0)
    if prompt_tps is None and prompt_tokens and first and first > 0 and not cached:
        prompt_tps = prompt_tokens / first

    decode_tps = t.get("predicted_per_second")
    decode_src = "engine"
    if decode_tps is None and predicted_n and predicted_ms and predicted_ms > 0:
        decode_tps = predicted_n / (predicted_ms / 1000.0)
    if decode_tps is None and first is not None and gen > 1 and total > first:
        decode_tps = (gen - 1) / (total - first)
        decode_src = "client"

    draft_n = t.get("draft_n") if t.get("draft_n") is not None else u.get("draft_tokens")
    draft_n_acc = t.get("draft_n_accepted") if t.get("draft_n_accepted") is not None else u.get("draft_tokens_accepted")

    return {
        "ok": err is None and first is not None,
        "err": err,
        "finish_reason": finish_reason,
        "ttft_s": None if first is None else round(first, 4),
        "total_s": round(total, 4),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "prompt_tps": None if prompt_tps is None else round(prompt_tps, 2),
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "generated_tokens": gen,
        "decode_tps": None if decode_tps is None else round(decode_tps, 2),
        "decode_src": decode_src,
        "draft_n": draft_n,
        "draft_n_accepted": draft_n_acc,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gufo", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=18083)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gufo-cache-") as tmp:
        cache = Path(tmp)
        prompt = build_synthetic_prompt(1105, "DISK-CACHE-32K")
        messages = [{"role": "user", "content": prompt}]
        for phase, limit in (("cold", 64), ("restart", 128)):
            cmd = [
                str(args.gufo.resolve(strict=True)), "serve", "--host", "127.0.0.1",
                "--port", str(args.port), "--sessions", "1", "llm",
                "--model", str(args.model.resolve(strict=True)),
                "--served-model-name", "qwen4-35b-a3b", "--context", "32768",
                "--speculative", "mtp", "--mtp-model", str(args.model.resolve()),
                "--cache-disk", str(cache), "--think", "off",
            ]
            proc = subprocess.Popen(cmd, start_new_session=True,
                                    env=dict(os.environ, GUFO_DENSE_Q4K="1"))
            try:
                wait_ready(args.port, proc, timeout=180)
                time.sleep(0.5)
                result = chat_stream(args.port, messages, limit, engine="gufo")
                if not result["ok"] or result["err"] or not result["content"]:
                    raise RuntimeError(result["err"] or "Empty response")
                print(phase, {k: result[k] for k in (
                    "ttft_s", "cached_tokens", "prompt_tps", "decode_tps"
                )}, flush=True)
                if phase == "restart" and not (result["cached_tokens"] or 0):
                    raise RuntimeError("No cached tokens after restart")
                if phase == "cold":
                    messages.extend([
                        {"role": "assistant", "content": result["content"]},
                        {"role": "user", "content": "Based on the telemetry records above, "
                         "identify the top 3 operational anomalies or patterns and recommend "
                         "concrete monitoring thresholds in about 180 words."},
                    ])
                    time.sleep(1.5)
            finally:
                stop_server(proc)


if __name__ == "__main__":
    main()
