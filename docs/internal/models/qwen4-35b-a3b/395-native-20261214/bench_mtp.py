"""Repeat the December 11 single-session MTP HTTP workload on Linux."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "395-20261211"))
from bench_disk_cache import build_synthetic_prompt, chat_stream, stop_server, wait_ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gufo", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=18547)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    model = str(args.model.resolve(strict=True))
    cmd = [
        str(args.gufo.resolve(strict=True)), "serve", "--host", "127.0.0.1",
        "--port", str(args.port), "--sessions", "1", "llm", "--model", model,
        "--served-model-name", "qwen4-35b-a3b", "--context", "32768",
        "--log-progress", "--speculative", "mtp", "--mtp-model", model,
    ]
    proc = subprocess.Popen(cmd, start_new_session=True, stdout=sys.stderr,
                            env=dict(os.environ, GUFO_DENSE_Q4K="0"))
    try:
        wait_ready(args.port, proc)
        time.sleep(1)
        for index in args.rounds:
            prompt = build_synthetic_prompt(16, f"SPEC-gufo-on-R{index}")
            row = chat_stream(args.port, [{"role": "user", "content": prompt}],
                              args.tokens, engine="gufo")
            for key in ("content", "reasoning"):
                row[key] = hashlib.sha256(row[key].encode()).hexdigest()
            print(json.dumps(row), flush=True)
            if not (row["ok"] and row["draft_n"] and row["generated_tokens"] == args.tokens):
                raise RuntimeError("Incomplete response or no MTP drafts")
    finally:
        stop_server(proc)


if __name__ == "__main__":
    main()
