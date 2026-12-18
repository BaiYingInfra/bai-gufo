"""Summarize the benchmark-specific rocprofv3 traces, excluding model load."""
from collections import Counter
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "tools/prof"))
import prof


def kernel(symbol):
    return re.sub("<.*", "", prof.short(symbol)).split("::")[-1].split()[-1]


def summarize(mode, database):
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT ks.display_name, kd.start, kd.end
            FROM rocpd_kernel_dispatch kd
            JOIN rocpd_info_kernel_symbol ks ON ks.id = kd.kernel_id
            ORDER BY kd.start
        """).fetchall()
    # These traces contain one warm/timed pp pair or a prefix plus decode.
    # Validate the split before using this analysis on another trace.
    rows = prof.split_passes(rows, 5_000_000)[-1]
    boundaries = [i for i, row in enumerate(rows) if kernel(row[0]) == "mul_mat_vec_q8_rescore"]
    if len(boundaries) < 2:
        raise ValueError("Missing warmup/prefix or timed output")
    rows = rows[boundaries[0] + 1:]
    totals, counts = Counter(), Counter()
    busy = end = 0
    for name, start, stop in rows:
        key = kernel(name)
        counts[key] += 1
        totals[key] += (stop - start) / 1e6
        busy += max(0, stop - max(start, end))
        end = max(end, stop)
    span = (end - rows[0][1]) / 1e6
    print(mode, len(rows), round(span, 3), round(busy / 1e6, 3), round(100 * busy / 1e6 / span, 2))
    for key, ms in totals.most_common(15):
        print(key, counts[key], round(ms, 3), round(100 * ms / span, 2))


if __name__ == "__main__":
    for mode in ("pp", "ar", "http"):
        summarize(mode, Path(sys.argv[1]) / mode / "prof_results.db")
