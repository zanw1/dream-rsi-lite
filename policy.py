#!/usr/bin/env python3
"""Adaptive exploration policy pieces ported (method only, own code) from
Dream-RSI plan_grid / heuristic-proposer design, adapted to make.fun rounds.

Pieces:
1. plan_next_round(history) - plan_grid analogue: from completed-round
   history only (prefix-only), decide next round probe cap (width) and
   mode, with a factual reason. Conservative fallback when history thin.
2. compose_batch(candidates, cap, history) - dynamic portfolio: slots for
   exploitation (routes with a past successful anchor), exploration (new
   route names), at most 1 recovery (repairable failure). A route with a
   past anchor is never permanently closed by a later failure.
3. adjust_beta(beta, recent) - cross-round small-step beta adjustment:
   plateau + higher-beta attainment -> +0.1..0.2; high beta tried through
   plateau without attainment -> -0.1; improving -> keep; thin -> 0.6.
4. Decision traces: replay emits per-round (field, round, cap, mode,
   revealed best) rows for between-round diagnosis; never fed back into
   the same round's decision (prefix-only).

Stdlib only. Run: python3 policy.py  (replay validation vs adaptive base)
"""
import json, re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent


def route_key(name):
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())[:24]


def plan_next_round(history, fallback_cap=5, hard_max_cap=8):
    """history: list of dicts {round, best_gain, n_probes, n_new_routes,
    n_fixable} for completed rounds of one field, oldest first.
    Returns {cap, mode, reason}. Prefix-only: uses completed rounds only."""
    if len(history) < 3 and not any((h.get("best_gain") or 0) >= 3 for h in history):
        # thin history: still apply plateau counting (replay showed a flat
        # bootstrap cap scores worse than the adaptive rule, 0.3854<0.3985)
        pass
    since_gain = 0
    for h in reversed(history):
        if h.get("rested"):
            continue          # a rest round is not evidence of plateau
        if (h.get("best_gain") or 0) >= 3:
            break
        since_gain += 1
    if history and history[-1].get("rested"):
        return {"cap": min(hard_max_cap, fallback_cap + 3), "mode": "widen",
                "reason": "post-rest widen, must include >=1 structurally new route"}
    if since_gain < 2:
        return {"cap": min(fallback_cap, hard_max_cap), "mode": "exploit",
                "reason": "gain within last 2 rounds, normal width"}
    if since_gain < 4:
        return {"cap": 2, "mode": "narrow",
                "reason": "%d rounds no qualifying gain, narrow to structural probes" % since_gain}
    if since_gain == 4:
        return {"cap": 0, "mode": "rest",
                "reason": "4 rounds no qualifying gain, rest one round (guard check only)"}
    return {"cap": min(hard_max_cap, fallback_cap + 3), "mode": "widen",
            "reason": "post-rest widen, must include >=1 structurally new route"}


def compose_batch(candidates, cap, history_by_route):
    """Order candidates into a portfolio batch of size <= cap.
    candidates: attempt dicts (name, fail_class). history_by_route:
    route_key -> {best_gain, last_fail_class, n_seen} from prior rounds only.
    Roles: recovery (<=1, repairable failure with past anchor or unseen fix),
    exploitation (past anchor gain>=3), exploration (new route name).
    Anchor protection: past anchor keeps a route eligible despite later
    failure; hard_unrecoverable without anchor is deprioritized last."""
    if cap <= 0:
        return []
    recovery, exploit, explore, rest = [], [], [], []
    for c in candidates:
        h = history_by_route.get(route_key(c.get("name")), {})
        anchor = (h.get("best_gain") or 0) >= 3
        if c.get("fail_class") == "fixable" or h.get("last_fail_class") == "fixable":
            recovery.append(c)
        elif anchor:
            exploit.append(c)
        elif h.get("n_seen", 0) == 0:
            explore.append(c)
        elif c.get("fail_class") == "hard_unrecoverable" and not anchor:
            rest.append(c)
        else:
            exploit.append(c)
    batch = []
    if recovery:
        batch.append(recovery[0])          # at most one recovery slot
    # exploration representation before filling with exploitation
    if explore and len(batch) < cap:
        batch.append(explore[0]); explore = explore[1:]
    for pool in (exploit, explore, recovery[1:], rest):
        for c in pool:
            if len(batch) >= cap:
                return batch
            if c not in batch:
                batch.append(c)
    return batch[:cap]


def adjust_beta(beta, recent):
    """recent: list of {best_gain, beta_used, attainment} last 2-3 rounds."""
    if len(recent) < 2:
        return 0.6
    gains = [r.get("best_gain") or 0 for r in recent]
    if gains[-1] >= 3:
        return beta                      # still improving: keep
    plateau = all(g < 3 for g in gains)
    hi = [r for r in recent if (r.get("beta_used") or 0) >= 0.75]
    if plateau and hi and max((r.get("attainment") or 0) for r in hi) <= 0:
        return max(0.0, round(beta - 0.1, 2))   # high beta tried, no payoff
    if plateau:
        return min(1.0, round(beta + 0.15, 2))  # plateau: widen a step
    return beta


# ---------------- replay validation ----------------

def load():
    rows = [json.loads(l) for l in (HERE / "attempts.jsonl").read_text().splitlines()]
    by_field = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_field[r["field"]][r["round"]].append(r)
    ledger = (Path.home() / "workspace/goals/make-fun/hidden_files/paid-pilot-ledger.md").read_text(
        encoding="utf-8", errors="replace")
    KEY = {"Maze": "maze-path", "Grid": "grid-path", "GroupBy": "jsonl-groupby",
           "Sudoku": "sudoku-9x9", "Subset": "subset-sum", "MaxClique": "max-clique",
           "Max Clique": "max-clique", "Count Unique": "count-unique",
           "JSONL Crunch": "jsonl-crunch", "Skyscrapers": "skyscrapers",
           "Sorted": "sorted-line", "Tiny": "tiny-rle"}
    valuable, cur = set(), None
    for line in ledger.splitlines():
        m = re.search(r"第\s*(\d+)\s*轮", line)
        if line.startswith("###") and m:
            cur = int(m.group(1))
        if cur and ("已提交" in line or "已推库提交" in line) and "0场" not in line[:60]:
            for k, f in KEY.items():
                if k in line:
                    valuable.add((f, cur))
    return rows, by_field, valuable


def gain(r):
    return r["gain_pct"] if isinstance(r.get("gain_pct"), (int, float)) else 0.0


def replay_variant(use_portfolio=False, use_plan=False, trace_out=None):
    rows, by_field, valuable = load()
    scores, missed, total_probes = [], [], 0
    traces = []
    for field, rounds in by_field.items():
        rlist = sorted(rounds)
        all_probes = sum(len(rounds[r]) for r in rlist)
        best_possible = max([gain(r) for r in rows if r["field"] == field] + [0.01])
        revealed = used = 0
        best = 0.0
        since_gain = 0
        history = []               # completed rounds only (prefix)
        hist_route = {}
        points = [(0.0, 0.0)]
        for rnd in rlist:
            if use_plan:
                plan = plan_next_round(history)
                cap, mode = plan["cap"], plan["mode"]
                if mode in ("bootstrap", "exploit"):
                    cap = 999      # normal width = probe all recorded
                elif mode == "widen":
                    cap = 999
            else:
                cap = 999 if since_gain < 2 else (2 if since_gain < 4 else (0 if since_gain == 4 else 999))
                mode = "adaptive"
            if cap == 0:
                if (field, rnd) in valuable:
                    missed.append((field, rnd))
                traces.append({"field": field, "round": rnd, "cap": 0, "mode": mode,
                               "revealed_best": None})
                history.append({"round": rnd, "best_gain": 0, "n_probes": 0, "rested": True})
                since_gain += 1
                continue
            cands = rounds[rnd]
            if use_portfolio and cap < len(cands):
                probes = compose_batch(cands, cap, hist_route)
            else:
                probes = cands[:cap]
            revealed += len(probes); used += 1
            rb = max([gain(p) for p in probes] + [0])
            since_gain = 0 if rb >= 3 else since_gain + 1
            best = max(best, rb)
            points.append((revealed / all_probes, min(best / best_possible, 1.0)))
            traces.append({"field": field, "round": rnd, "cap": cap, "mode": mode,
                           "revealed_best": rb})
            history.append({"round": rnd, "best_gain": rb, "n_probes": len(probes)})
            for p in probes:       # update route history AFTER the round
                k = route_key(p.get("name"))
                h = hist_route.setdefault(k, {"best_gain": 0, "n_seen": 0,
                                              "last_fail_class": None})
                h["best_gain"] = max(h["best_gain"], gain(p))
                h["n_seen"] += 1
                h["last_fail_class"] = p.get("fail_class")
        points.append((1.0, points[-1][1]))
        auc = sum((points[i + 1][0] - points[i][0]) * points[i][1]
                  for i in range(len(points) - 1))
        scores.append(auc - 0.05 * (used / max(len(rlist), 1)))
        total_probes += revealed
    if trace_out:
        Path(trace_out).write_text("\n".join(json.dumps(t) for t in traces) + "\n")
    return {"score": round(sum(scores) / len(scores), 4), "probes": total_probes,
            "missed": sorted(missed), "trace_rows": len(traces)}


if __name__ == "__main__":
    base = replay_variant()
    print("adaptive base            ", base)
    port = replay_variant(use_portfolio=True)
    print("adaptive+portfolio batch ", port)
    plan = replay_variant(use_plan=True, trace_out=HERE / "decision_traces.jsonl")
    print("plan_next_round+traces   ", plan)
    both = replay_variant(use_portfolio=True, use_plan=True)
    print("plan+portfolio           ", both)
    print("beta examples:", adjust_beta(0.6, []),
          adjust_beta(0.6, [{"best_gain": 0}, {"best_gain": 0}]),
          adjust_beta(0.85, [{"best_gain": 0, "beta_used": 0.85, "attainment": 0},
                             {"best_gain": 0, "beta_used": 0.85, "attainment": 0}]),
          adjust_beta(0.6, [{"best_gain": 5}, {"best_gain": 4}]))
