"""Verify archived native runs and report speed independently of correctness."""
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

root = Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, what):
    if not condition:
        raise ValueError(what)


def main():
    ar_hashes = set()
    validation = set()
    signatures = []
    for label in ("fix", "tuned"):
        data = (root / f"{label}.txt").read_text()
        validation.add(next(line for line in data.splitlines() if "[Prefill Validation]" in line))
        hashes = re.findall(r"output_sha256=([a-f0-9]{64})", data)
        require(len(hashes) == 8, label)
        ar_hashes.update(hashes)
        for metric in ("tg128", "pp2048"):
            values = re.findall(metric + r"\s+\|\s+([\d.]+)", data)
            require(len(values) == 2, metric)
            print(label, metric, values, round(mean(map(float, values)), 3))
        rates = []
        for i in (1, 2):
            rows = read(root / f"{label}-http{i}.jsonl")
            require(len(rows) == 3 and all(row["ok"] and row["generated_tokens"] == 512
                                           and row["draft_n"] for row in rows), label)
            signatures.append([(r["content"], r["reasoning"], r["draft_n"],
                                r["draft_n_accepted"]) for r in rows])
            rates.extend(r["decode_tps"] for r in rows[1:])
        print(label, "mtp", rates, mean(rates))
    require(len(ar_hashes) == len(validation) == 1, "decode or validation drift")
    require(all(s == signatures[0] for s in signatures), "MTP drift")
    print(*validation)
    for mode in ("off", "mtp"):
        base, candidate = [read(root / f"{label}-{mode}.jsonl") for label in ("fix", "tuned")]
        require(len(base) == len(candidate) == 8, mode)
        for old, new in zip(base, candidate):
            for row in (old, new):
                require(hashlib.sha256(row["response"].encode()).hexdigest() == row["sha256"], mode)
            require(old == new, old["id"])
        print(mode, "8 identical responses, strict passes", [r["id"] for r in base if r["correct"]])


if __name__ == "__main__":
    main()
