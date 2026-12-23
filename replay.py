#!/usr/bin/env python3
"""Offline replay of exploration policies over attempts.jsonl.
Own implementation, stdlib only; method spirit from Dream-RSI Eq.1:
score = normalized quality-cost frontier AUC - lambda * serial penalty.
Quality per field = cumulative best gain_pct revealed / field best gain.
Cost = probes revealed / total probes in field. Serial penalty =
rounds used / total rounds in field (proxy for sequential rounds).
Valuable events (must not be missed) = ledger submission rounds per field.
"""
import json, re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
rows = [json.loads(l) for l in (HERE / "attempts.jsonl").read_text().splitlines()]
by_field = defaultdict(lambda: defaultdict(list))
for r in rows:
    by_field[r["field"]][r["round"]].append(r)

# valuable events from ledger
ledger = (Path.home() / "workspace/goals/make-fun/hidden_files/paid-pilot-ledger.md").read_text(encoding="utf-8", errors="replace")
KEY = {"Maze": "maze-path", "Grid": "grid-path", "GroupBy": "jsonl-groupby",
       "Sudoku": "sudoku-9x9", "Subset": "subset-sum", "MaxClique": "max-clique",
       "Max Clique": "max-clique", "Count Unique": "count-unique",
       "JSONL Crunch": "jsonl-crunch", "Skyscrapers": "skyscrapers",
       "Sorted": "sorted-line", "Tiny": "tiny-rle"}
valuable = set()
cur_round = None
for line in ledger.splitlines():
    m = re.search(r"第\s*(\d+)\s*轮", line)
    if line.startswith("###") and m:
        cur_round = int(m.group(1))
    if cur_round and ("已提交" in line or "已推库提交" in line) and "0场" not in line[:60]:
        for k, f in KEY.items():
            if k in line:
                valuable.add((f, cur_round))

def gain(r):
    return r["gain_pct"] if isinstance(r["gain_pct"], (int, float)) else 0.0

def replay(policy):
    """policy(state)->probe cap this round or 0 to skip round.
    state: rounds_since_gain, last_gain, round_idx"""
    total_probes = total_rounds_used = 0
    scores, missed = [], []
    for field, rounds in by_field.items():
        rlist = sorted(rounds)
        all_probes = sum(len(rounds[r]) for r in rlist)
        best_possible = max([gain(r) for r in rows if r["field"] == field] + [0.01])
        revealed = used_rounds = 0
        best = 0.0
        since_gain = 0
        points = [(0.0, 0.0)]
        stopped = False
        for i, rnd in enumerate(rlist):
            cap = policy(since_gain, i)
            if cap == 0:
                if (field, rnd) in valuable:
                    missed.append((field, rnd))
                since_gain += 1
                continue
            probes = rounds[rnd][:cap] if cap else rounds[rnd]
            revealed += len(probes); used_rounds += 1
            round_best = max([gain(p) for p in probes] + [0])
            if round_best >= 3:
                since_gain = 0
            else:
                since_gain += 1
            best = max(best, round_best)
            points.append((revealed / all_probes, min(best / best_possible, 1.0)))
            if (field, rnd) in valuable and cap < len(rounds[rnd]):
                pass  # submission may come from combo; count only full skip as miss
        points.append((1.0, points[-1][1]))
        auc = sum((points[i+1][0]-points[i][0]) * points[i][1] for i in range(len(points)-1))
        serial = used_rounds / max(len(rlist), 1)
        scores.append(auc - 0.05 * serial)
        total_probes += revealed; total_rounds_used += used_rounds
    return {"score": round(sum(scores)/len(scores), 4), "probes": total_probes,
            "rounds_used": total_rounds_used, "missed": sorted(missed)}

POLICIES = {
    "fixed_current(>=3,无剪枝)": lambda sg, i: 999,
    "low_beta(cap3,2轮无达标停)": lambda sg, i: 3 if sg < 2 else 0,
    "low_beta_soft(cap3,3轮无达标停)": lambda sg, i: 3 if sg < 3 else 0,
    "high_beta(全探,永不停)": lambda sg, i: 999,
    "adaptive(平台2轮cap2,4轮停1轮再加宽)": lambda sg, i: 999 if sg < 2 else (2 if sg < 4 else (0 if sg == 4 else 999)),
    "adaptive2(cap4,平台3轮后隔轮探)": lambda sg, i: 4 if sg < 3 else (4 if i % 2 == 0 else 0),
}
base = None
for name, pol in POLICIES.items():
    res = replay(pol)
    if base is None:
        base = res
    saved = base["probes"] - res["probes"]
    print(f"{name:42s} score={res['score']:.4f} probes={res['probes']} "
          f"saved_vs_fixed={saved} ({saved/base['probes']*100:.1f}%) "
          f"rounds_used={res['rounds_used']} missed_submissions={len(res['missed'])} {res['missed'][:6]}")
print(f"\nvaluable submission events in ledger: {len(valuable)}")
print(f"total probes in ledger: {len(rows)}, fields: {len(by_field)}")
