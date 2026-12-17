"""Re-score resolved forecasts offline: what would a post-processing change have done
to the peer score? No LLM calls. Network use is read-only Metaculus GETs (optional).

Formulas are Metaculus' own (scoring/score_math.py in github.com/Metaculus/metaculus):
  peer     = 100 * K/(K-1) * ln(p / crowd_geometric_mean)   (numeric/discrete: / 2)
  baseline = 100 * ln(p*K) / ln(K)                           (binary, multiple choice)
           = 100 * ln(pmf[b] / base) / 2                     (numeric/discrete)
The bot posts one forecast per question and keeps it, so changing it moves the
time-averaged peer score by 100 * coverage * (ln p_new - ln p_old) [/2 continuous].
The crowd term cancels, so the crowd's forecasts are not needed.
self_check() rebuilds every baseline score from the API to show p is read correctly.

Usage:
  python rescore.py --log ../metac-bot-log/logs/forecasts.jsonl   # fetch + report
  python rescore.py --cache .local/rescore_cache.json             # report from cache
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Callable

import upgrades

CONTINUOUS = ("numeric", "discrete", "date")


def pmf_from_cdf(cdf: list[float]) -> list[float]:
    return [cdf[0]] + [cdf[i] - cdf[i - 1] for i in range(1, len(cdf))] + [1 - cdf[-1]]


def _location(scaling: dict, value: float) -> float:
    lo, hi, zp = scaling["range_min"], scaling["range_max"], scaling["zero_point"]
    if zp is None:
        return (value - lo) / (hi - lo)
    return math.log((value - zp) / (lo - zp)) / math.log((hi - zp) / (lo - zp))


def resolution_bucket(q: dict, n_cdf: int) -> int:
    """Index into pmf_from_cdf(): 0 = below range, n_cdf = above range."""
    r = q["resolution"]
    if r == "below_lower_bound":
        return 0
    if r == "above_upper_bound":
        return n_cdf
    x = _location(q["scaling"], float(r))
    if x < 0:
        return 0
    if x > 1:
        return n_cdf
    bins = n_cdf - 1
    return min(int(x * bins), bins - 1) + 1


def outcome_prob(q: dict, values: list[float]) -> float:
    """Probability (bin mass for continuous) the forecast put on what happened."""
    t = q["type"]
    if t == "binary":
        return values[1] if q["resolution"] == "yes" else values[0]
    if t == "multiple_choice":
        return values[q["options"].index(q["resolution"])]
    return pmf_from_cdf(values)[resolution_bucket(q, len(values))]


def baseline_spot(q: dict, values: list[float]) -> float:
    p = outcome_prob(q, values)
    if q["type"] == "binary":
        return 100 * math.log(p * 2) / math.log(2)
    if q["type"] == "multiple_choice":
        k = len(q["options"])
        return 100 * math.log(p * k) / math.log(k)
    n = len(values)
    b = resolution_bucket(q, n)
    s = q["scaling"]
    if b in (0, n):
        base = 0.05
    else:
        base = (1 - 0.05 * (bool(s["open_upper_bound"]) + bool(s["open_lower_bound"]))) / (n - 1)
    return 100 * math.log(p / base) / 2


def rows_from_posts(posts: dict) -> list[dict]:
    """Scored rows: one per resolved question with the bot's own forecast and score."""
    rows = []
    for pid, post in posts.items():
        q = post["question"]
        mf = q.get("my_forecasts") or {}
        sd = mf.get("score_data") or {}
        if q.get("resolution") in (None, "annulled", "ambiguous") or not mf.get("history"):
            continue
        if sd.get("peer_score") is None:
            continue
        rows.append({
            "pid": int(pid), "q": q, "values": mf["history"][-1]["forecast_values"],
            "peer": sd["peer_score"], "baseline": sd["baseline_score"], "coverage": sd["coverage"],
            "resolved_at": q.get("actual_resolve_time") or "",
        })
    rows.sort(key=lambda r: r["resolved_at"])
    return rows


def delta_peer(row: dict, new_values: list[float]) -> float:
    q = row["q"]
    half = 0.5 if q["type"] in CONTINUOUS else 1.0
    old, new = outcome_prob(q, row["values"]), outcome_prob(q, new_values)
    return 100 * half * row["coverage"] * (math.log(max(new, 1e-12)) - math.log(old))


def self_check(rows: list[dict], tolerance: float = 0.5) -> list[int]:
    """Post ids whose API baseline score this module cannot rebuild."""
    return [r["pid"] for r in rows
            if abs(baseline_spot(r["q"], r["values"]) * r["coverage"] - r["baseline"]) > tolerance]


# Candidate post-processing. Each takes (values, question) and returns new values.
def binary_shift(shift: float) -> Callable:
    def f(values, q):
        p = upgrades.logit_shift(values[1], shift)
        return [1 - p, p]
    return f


def mc_flatten(weight: float) -> Callable:
    def f(values, q):
        k = len(values)
        return [(1 - weight) * p + weight / k for p in values]
    return f


def continuous_scale(scale: float, uniform_weight: float = 0.0) -> Callable:
    """Stretch (scale > 1) or squeeze (< 1) the CDF around its median, then mix in a
    uniform CDF. Out-of-range masses at each end are kept."""
    def f(c, q):
        n = len(c)
        m = next(i for i, v in enumerate(c) if v >= 0.5) / (n - 1)

        def old(y):
            if y <= 0:
                return c[0]
            if y >= 1:
                return c[-1]
            i = y * (n - 1)
            j = int(i)
            return c[j] if j + 1 >= n else c[j] + (c[j + 1] - c[j]) * (i - j)

        new = [old(m + (i / (n - 1) - m) / scale) for i in range(n)]
        s = q["scaling"]
        lo = 0.01 if s["open_lower_bound"] else 0.0
        hi = 0.99 if s["open_upper_bound"] else 1.0
        out = [(1 - uniform_weight) * a + uniform_weight * (lo + (hi - lo) * i / (n - 1))
               for i, a in enumerate(new)]
        for i in range(1, n):
            out[i] = max(out[i], out[i - 1] + 5e-5)
        return out
    return f


CANDIDATES = {
    "binary": {f"shift {s:+.1f}": binary_shift(s) for s in (-0.8, -0.6, -0.4, -0.2, 0.2)},
    "multiple_choice": {f"flatten {w:.1f}": mc_flatten(w) for w in (0.1, 0.2, 0.3)},
    "continuous": {
        **{f"widen x{s}": continuous_scale(s) for s in (1.2, 1.5)},
        **{f"uniform {w}": continuous_scale(1.0, w) for w in (0.05, 0.1)},
        **{f"squeeze x{s} +uniform 0.05": continuous_scale(s, 0.05) for s in (0.8, 0.9)},
    },
}


def group(q: dict) -> str:
    return "continuous" if q["type"] in CONTINUOUS else q["type"]


def report(rows: list[dict]) -> list[dict]:
    """Per type and candidate: total peer change, and the change on the earlier and
    later half (by resolve time) so a gain carried by one batch shows up."""
    out = []
    for kind, cands in CANDIDATES.items():
        sub = [r for r in rows if group(r["q"]) == kind]
        if not sub:
            continue
        half = len(sub) // 2
        actual = sum(r["peer"] for r in sub)
        for name, fn in cands.items():
            d = [delta_peer(r, fn(r["values"], r["q"])) for r in sub]
            out.append({
                "type": kind, "n": len(sub), "candidate": name, "actual_peer": actual,
                "delta": sum(d), "delta_early": sum(d[:half]), "delta_late": sum(d[half:]),
                "helped": sum(x > 0 for x in d), "hurt": sum(x < 0 for x in d),
                "worst": min(d),
            })
    return out


def fetch_posts(post_ids: list[int], token: str, pause: float = 0.7) -> dict:
    posts = {}
    for pid in post_ids:
        req = urllib.request.Request(f"https://www.metaculus.com/api/posts/{pid}/",
                                     headers={"Authorization": f"Token {token}"})
        posts[str(pid)] = json.load(urllib.request.urlopen(req, timeout=40))
        time.sleep(pause)
    return posts


def published_post_ids(log_path: Path) -> list[int]:
    ids = set()
    for line in log_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if any(a.get("role") == "main" and a.get("published") and a.get("ok") for a in row["arms"]):
            ids.add(row["post_id"])
    return sorted(ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", type=Path, help="forecasts.jsonl; fetches resolved posts (read-only)")
    ap.add_argument("--cache", type=Path, default=Path(".local/rescore_cache.json"))
    args = ap.parse_args()
    if args.log:
        from dotenv import load_dotenv
        load_dotenv()
        posts = fetch_posts(published_post_ids(args.log), os.environ["METACULUS_TOKEN"])
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_text(json.dumps(posts), encoding="utf-8")
    posts = json.loads(args.cache.read_text(encoding="utf-8"))
    rows = rows_from_posts(posts)
    bad = self_check(rows)
    print(f"{len(rows)} scored questions; baseline rebuilt for {len(rows) - len(bad)}"
          + (f" (mismatch: {bad})" if bad else ""))
    for r in report(rows):
        print(f"{r['type']:<16} n={r['n']:<3} actual {r['actual_peer']:+7.1f}  {r['candidate']:<26}"
              f" delta {r['delta']:+7.1f}  early {r['delta_early']:+7.1f}  late {r['delta_late']:+7.1f}"
              f"  helped {r['helped']:>2} hurt {r['hurt']:>2} worst {r['worst']:+6.1f}")


if __name__ == "__main__":
    main()
