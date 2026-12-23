#!/usr/bin/env python3
"""Extract structured attempt ledger from paid-pilot REPORT.md files.
Method borrowed from Dream-RSI (history as replay simulator); code written
from scratch, stdlib only. Extraction is heuristic regex over probe bullet
lines; anything not confidently parsed is marked unknown, never invented.
"""
import json, re, statistics
from pathlib import Path

ROOT = Path.home() / "workspace/make.fun/paid-pilot"
OUT = Path(__file__).parent / "attempts.jsonl"

RATIO = re.compile(r"\b([01]\.\d{3,4})\b")
PCT = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%")
PROBE = re.compile(r"^-\s+\*\*([A-Za-z0-9_][\w\-]*)\*\*|^-\s+([A-Za-z][\w\-]{2,})\s*[（(]")
SUBMIT_WORDS = ("已提交", "已推库提交", "提交 **", "stage submitted", "stage checked")
REJECT_WORDS = ("否决", "封口", "淘汰", "回退", "噪声", "更慢", "灾难", "NO-GO", "不采纳", "放弃")

def classify(line, gain):
    if any(w in line for w in ("灾难", "错答", "不正确", "假捷径", "P0")):
        return "hard_unrecoverable"
    if any(w in line for w in ("bug", "修复", "守卫")):
        return "fixable"
    if gain is not None and gain >= 3:
        return "adopted_candidate"
    return "weak_underexplored"

rows = []
for rep in sorted(ROOT.glob("*/variants/round*/REPORT.md")):
    field = rep.parts[-4]
    m = re.search(r"round(\d+)", rep.parts[-2])
    if not m:
        continue
    rnd = int(m.group(1))
    text = rep.read_text(encoding="utf-8", errors="replace")
    submitted_names = set()
    for line in text.splitlines():
        if any(w in line for w in SUBMIT_WORDS):
            for nm in re.findall(r"\*\*([A-Za-z0-9_][\w\-]*)\*\*", line):
                submitted_names.add(nm)
            for nm in re.findall(r"\b([a-z][A-Za-z0-9_]{3,})\b", line):
                submitted_names.add(nm)
    for line in text.splitlines():
        pm = PROBE.match(line.strip())
        if not pm:
            continue
        name = pm.group(1) or pm.group(2)
        if name in ("pi", "entry", "combo") and not pm.group(1):
            pass
        ratios = [float(x) for x in RATIO.findall(line) if 0.5 < float(x) < 1.5]
        gain = None
        if ratios:
            gain = round((1 - statistics.median(ratios)) * 100, 2)
        else:
            pcts = [float(x) for x in PCT.findall(line)]
            # only trust explicit negative-time style "-3.5%" as gain
            neg = [p for p in pcts if p < 0]
            if neg:
                gain = round(-statistics.median(neg), 2)
        rejected = any(w in line for w in REJECT_WORDS)
        rows.append({
            "field": field, "round": rnd, "probe": name,
            "parent": "unknown",
            "gain_pct": gain if gain is not None else "unknown",
            "rejected": rejected,
            "submitted": name in submitted_names,
            "fail_class": classify(line, gain),
            "source": str(rep.relative_to(Path.home())),
        })

# submitted names from ledger (authoritative)
ledger = (Path.home() / "workspace/goals/make-fun/hidden_files/paid-pilot-ledger.md").read_text(encoding="utf-8", errors="replace")
ledger_submitted = set(re.findall(r"\b([A-Za-z][A-Za-z0-9_]{2,})\s*(?:已提交|已推库)", ledger))
for r in rows:
    if r["probe"] in ledger_submitted:
        r["submitted"] = True

# repeated hopeless: same probe name >=3 times, never gain>=3, never submitted
from collections import Counter, defaultdict
cnt = Counter((r["field"], r["probe"]) for r in rows)
best = defaultdict(lambda: -999)
for r in rows:
    if isinstance(r["gain_pct"], (int, float)):
        best[(r["field"], r["probe"])] = max(best[(r["field"], r["probe"])], r["gain_pct"])
for r in rows:
    k = (r["field"], r["probe"])
    if cnt[k] >= 3 and best[k] < 3 and not r["submitted"] and r["fail_class"] == "weak_underexplored":
        r["fail_class"] = "repeated_hopeless"

rows.sort(key=lambda r: (r["field"], r["round"]))
with OUT.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
fields = sorted({r["field"] for r in rows})
print(f"rows={len(rows)} fields={len(fields)} {fields}")
print(f"rounds {min(r['round'] for r in rows)}-{max(r['round'] for r in rows)}")
print(f"gain known={sum(1 for r in rows if r['gain_pct']!='unknown')} submitted={sum(r['submitted'] for r in rows)}")
print(Counter(r["fail_class"] for r in rows))
