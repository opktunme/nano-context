"""Recompute the desktop table and verify cache and routing invariants offline."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYERS = 28
EXPERT_BYTES = 3_342_336
ARMS = {"stock": "Stock", "direct": "Direct", "equal": "FP8"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def layout(row):
    """Compute device bytes from page counts in the timing manifests."""
    n, pages, hot, cold, keep, answer = (
        int(row[k]) for k in ("capacity", "pages", "fp8_pages", "packed_pages", "retained", "reply")
    )
    check(pages == hot+cold and n == pages*64, "Inconsistent page counts")
    check(keep + answer <= n < keep + answer + 64, "Invalid output reservation")
    # Eight attention layers. Each token needs 16 bytes of scale and 132 of index per layer.
    kv_index = 8 * ((512*hot + 320*cold)*64 + n*(16 + 132))
    # Only the optimized capacity replay includes scratch in its reported reservation.
    scratch = (4*n + 4*pages + 1040 + 8*((n+511)//512)
               + 4096*4 + 516*4 + 2048*4 + 16*32*260*4)
    return n, kv_index + (scratch if row["test"] == "pyro" else 0)


def med(rows, column):
    return statistics.median(float(row[column]) for row in rows)


def verify():
    layouts = {(r["test"], r["arm"]): layout(r) for r in load("layouts.csv")}
    groups = defaultdict(list)
    pyro, single = load("pyro.csv"), load("capacity.csv")
    check(len(pyro) == 20 and len(single) == 21 and len(layouts) == 6, "Missing observations")
    check(len({r["hash"] for r in pyro}) == 1, "Pyrolab output digest changed")
    check(len({(r["trace"], r["predicted"]) for r in single}) == 1, "Forced trace changed")

    for test, rows in [("pyro", pyro), ("single", single)]:
        fast = test == "pyro"
        for i, r in enumerate(rows):
            cap, cache = layouts[test, r["arm"]]
            width = int(r["width" if fast else "enabled"])
            weight = int(r["expert" if fast else "live_expert_bytes"])
            check(weight == width*LAYERS*EXPERT_BYTES, f"Invalid weight capacity on {test} row {i}")
            check(cache == int(r["context" if fast else "cache_bytes"]), f"Bad {test} layout on row {i}")
            if fast:
                check(r["match"] == "1" and r["draft"] == "66", "Invalid output or draft capacity")
                check(int(r["run"]) == i and int(r["slots"]) == LAYERS*width, "Invalid optimized run")
                check((r["tokens"], r["passes"]) == ("345", "143"), "Changed verification trace")
                warmup = i < 4
            else:
                check(int(r["capacity"]) == cap and int(r["allowed"]) >= width, "Invalid capacity")
                check((r["prompt"], r["generation"], r["correct"]) == ("128", "28", "1"),
                      "Changed short generation trace")
                for prefix, tokens in [("generation", 28), ("fixed", 96)]:
                    misses, rem = divmod(int(r[prefix + "_h2d"]), EXPERT_BYTES)
                    hit = 100*(1 - misses / (tokens * LAYERS * 10))
                    check(not rem and abs(hit-float(r[prefix + "_hit"])) < 1e-6, "Bad hit counter")
                warmup = int(r["repeat"]) == 0

            check(r["warmup"] == str(int(warmup)), "Warm-up marker changed")
            if warmup:
                continue
            mode = ARMS[r["arm"]]
            if mode != "Stock":
                mode += ", slots capped" if width == (48 if fast else 18) else ", more weights"
            groups[test, mode].append(r)

    expected = load("summary.csv")
    check(len(expected) == len(groups) == 9, "Missing summary groups")
    recomputed = {}
    for target in expected:
        test, mode = target["test"], target["mode"]
        fast = test == "pyro"
        rates = "tps" if fast else "generation_tps"
        rows = groups[test, mode]
        values = [float(r[rates]) for r in rows]
        speed = statistics.median(values)
        baseline = med(groups[test, "Stock"], rates)
        summary = dict(
            n=len(values),
            cache_MB=med(rows, "context" if fast else "cache_bytes") / 1e6,
            enabled_per_layer=med(rows, "width" if fast else "enabled"),
            expert_GB=med(rows, "expert" if fast else "live_expert_bytes") / 1e9,
            median_tps=speed, min_tps=min(values), max_tps=max(values),
            vs_stock_pct=100*(speed/baseline-1),
            counter_MiB_per_token=(med(rows, "measured_h2d_MiB") if fast
                                   else med(rows, "generation_h2d") / (28 * 2**20)),
            hit_pct=None if fast else med(rows, "generation_hit"),
            forced_tps=None if fast else med(rows, "fixed_tps"),
        )
        for key, value in summary.items():
            matches = (target[key] == "" if value is None else
                       math.isclose(float(target[key]), value, rel_tol=1e-11, abs_tol=1e-11))
            check(matches, f"{test}, {mode}, {key}: recomputed {value}, stored {target[key]}")
        print(f'{test:7s} {mode:22s} {speed:6.2f} tok/s   {summary["vs_stock_pct"]:+5.1f}%')
        recomputed[test, mode] = speed
    check(set(recomputed) == set(groups), "Duplicate summary row")
    print("Verified 9 rows from 41 runs including 7 excluded warm-ups.")
    for test in ("pyro", "single"):
        gain = recomputed[test, "Direct, more weights"] / recomputed[test, "Direct, slots capped"]
        print(f"{test} Direct vs capped Direct: {100*(gain-1):+.2f}%")


if __name__ == "__main__":
    verify()
