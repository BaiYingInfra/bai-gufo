"""Run deterministic Qwen4 text probes and optionally compare a previous JSONL."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "395-20261211"))
from bench_disk_cache import build_synthetic_prompt, chat_stream, stop_server, wait_ready


def probes():
    yield "math", "只输出数字。一个仓库有128箱，每箱24瓶，取走736瓶，又退回18瓶。还剩几瓶？", "2354"
    yield "order", "甲比乙早到，丙在甲之前，丁在乙之后。仅按到达顺序输出四个汉字，不加标点。", "丙甲乙丁"
    yield "python", "What does this Python 3 code print? Give only the exact output.\na=[0,1,2,3,4,5]\na[1:4]=a[4:1:-1]\nprint(sum(a[::2]))", "7"
    yield "json", '只输出合法 JSON，不要代码块。把“上海有14个订单，退了3个”转成对象，键 city 表示城市，键 net 表示剩余订单数，使用整数。', {"city": "上海", "net": 11}
    yield "negation", "仅输出不含字母a的单词，按原顺序用逗号连接，不要空格。pear,fig,grape,kiwi,melon", "fig,kiwi,melon"
    yield "sql", "SQL table t(x) contains 1, 1, 2, NULL, 3. What does SELECT COUNT(DISTINCT x) FROM t WHERE x <> 2 return? Reply with only the integer.", "2"
    yield "logic", "If the lamp is on, the circuit is closed. The circuit is closed. Must the lamp be on? Answer only Yes or No.", "No"
    yield "retrieve", build_synthetic_prompt(520, "NATIVE", (213, "SPECIAL AUDIT NOTICE access_code=ORBIT-731")), "ORBIT-731"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gufo", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mode", choices=("off", "mtp"), required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--port", type=int, default=18547)
    args = parser.parse_args()
    ref = {}
    if args.reference:
        ref = {r["id"]: r for r in map(json.loads, args.reference.read_text().splitlines())}
    model = str(args.model.resolve(strict=True))
    cmd = [str(args.gufo.resolve(strict=True)), "serve", "--host", "127.0.0.1",
           "--port", str(args.port), "--sessions", "1", "llm", "--model", model,
           "--served-model-name", "qwen4-35b-a3b", "--context", "32768",
           "--speculative", args.mode]
    if args.mode == "mtp":
        cmd.extend(["--mtp-model", model])
    proc = subprocess.Popen(cmd, start_new_session=True, stdout=sys.stderr)
    passed = True
    drafts = 0
    try:
        wait_ready(args.port, proc)
        time.sleep(1)
        for name, prompt, expected in probes():
            row = chat_stream(args.port, [{"role": "user", "content": prompt}], 96, engine="gufo")
            answer = row["content"].strip()
            if name == "json":
                try:
                    answer = json.loads(answer)
                except ValueError:
                    answer = None
            digest = hashlib.sha256(row["content"].encode()).hexdigest()
            match = not args.reference or ref[name]["sha256"] == digest
            ok = row["ok"] and row["finish_reason"] == "stop" and answer == expected
            drafts += row["draft_n"] or 0
            print(json.dumps(dict(id=name, mode=args.mode, tokens=row["prompt_tokens"],
                                  response=row["content"], sha256=digest, correct=ok,
                                  matches=match, drafts=row["draft_n"]), ensure_ascii=False), flush=True)
            passed &= match and ok
    finally:
        stop_server(proc)
    if not passed or (args.mode == "mtp" and not drafts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
