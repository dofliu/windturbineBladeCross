# Merge v8 few-shot (existing) + practical-route completion runs; produce tables.
import json, statistics, math
from pathlib import Path
BH = Path("<WORKSPACE>")
v8 = json.load(open(BH / "paper/v8-experiments-B-results.json"))
pr = json.load(open(BH / "practical-route/results-pr.json"))

# unified records: (target, start_label, n, draw, mAP50, shared3, boxes, bg, P, R)
recs = []
for v in v8.values():
    if isinstance(v, dict) and "target" in v and "eval" in v and v.get("start") in ("source", "coco"):
        start = v["source"] if v["start"] == "source" else "COCO"
        pc = v["eval"]["per_class_ap50"]
        s3 = statistics.mean([pc[c] for c in ("crack", "erosion", "coating_damage")])
        recs.append(dict(target=v["target"], start=start, n=v["n_images"], draw=v["draw"],
                         map50=v["eval"]["mAP50"], shared3=round(s3, 4), boxes=v["n_boxes"],
                         P=v["eval"]["P"], R=v["eval"]["R"], origin="v8"))
for v in pr.values():
    pc = v["eval"]["per_class_ap50"]
    s3 = statistics.mean([pc[c] for c in ("crack", "erosion", "coating_damage") if c in pc])
    recs.append(dict(target=v["target"], start=v["start"], n=v["n_images"], draw=v["draw"],
                     map50=v["eval"]["mAP50"], shared3=round(s3, 4), boxes=v["n_boxes"],
                     bg=v.get("n_background"), P=v["eval"]["P"], R=v["eval"]["R"], origin="pr"))

CEIL = {"WTBD": 0.608, "WTBs2025": 0.307, "DTU": 0.696}
NEAREST = {"WTBD": "DTU", "WTBs2025": "DTU", "DTU": "WTBs2025"}
FARTHEST = {"WTBD": "WTBs2025", "WTBs2025": "WTBD", "DTU": "WTBD"}
ZERO = {("WTBD", "DTU"): 0.0014, ("WTBD", "WTBs2025"): 0.0055,
        ("WTBs2025", "DTU"): 0.0000, ("WTBs2025", "WTBD"): 0.0028,
        ("DTU", "WTBs2025"): 0.0066, ("DTU", "WTBD"): 0.0002, ("DTU", "MIX"): 0.0101}

def agg(tgt, start, n, key="map50"):
    x = [r[key] for r in recs if r["target"] == tgt and r["start"] == start and r["n"] == n]
    if not x: return None
    return dict(mean=round(statistics.mean(x), 4),
                sd=round(statistics.stdev(x), 4) if len(x) > 1 else 0.0,
                min=round(min(x), 4), max=round(max(x), 4), vals=x)

out = {}
for tgt in ("WTBD", "WTBs2025", "DTU"):
    starts = [NEAREST[tgt], FARTHEST[tgt], "COCO"] + (["MIX"] if tgt == "DTU" else [])
    print(f"\n## target {tgt} ceiling {CEIL[tgt]} 50%={CEIL[tgt]/2:.4f} nearest={NEAREST[tgt]} farthest={FARTHEST[tgt]}")
    for start in starts:
        row = []
        for n in (50, 100, 200, 400):
            a = agg(tgt, start, n); a3 = agg(tgt, start, n, "shared3")
            row.append(f"n{n}: {a['mean']:.4f}±{a['sd']:.4f} (min {a['min']:.4f}, s3 {a3['mean']:.4f})")
            out[f"{tgt}|{start}|{n}"] = dict(a, shared3_mean=a3["mean"])
        print(f"{start:9s} zero={ZERO.get((tgt,start),'n/a')} | " + " | ".join(row))
    # nearest win count
    wins = clear = 0
    for n in (50, 100, 200, 400):
        cand = {s: agg(tgt, s, n) for s in (NEAREST[tgt], FARTHEST[tgt], "COCO")}
        best = max(cand, key=lambda s: cand[s]["mean"])
        print(f"  n={n} best={best} " + " ".join(f"{s}={cand[s]['mean']:.4f}" for s in cand))
        if best == NEAREST[tgt]:
            wins += 1
            others = [cand[s] for s in cand if s != NEAREST[tgt]]
            if all(cand[NEAREST[tgt]]["mean"] - o["mean"] > max(cand[NEAREST[tgt]]["sd"], o["sd"]) for o in others):
                clear += 1
    print(f"  nearest wins {wins}/4, clear {clear}/4")
    out[f"{tgt}|nearest_wins"] = wins; out[f"{tgt}|nearest_clear"] = clear

def interp(tgt, start, thr, use_min=False):
    pts = []
    for n in (10, 25, 50, 100, 200, 400):
        a = agg(tgt, start, n)
        if a: pts.append((n, a["min"] if use_min else a["mean"]))
    if pts[0][1] >= thr: return f"<={pts[0][0]}"
    for (n1, y1), (n2, y2) in zip(pts, pts[1:]):
        if y1 < thr <= y2:
            f = (thr - y1) / (y2 - y1)
            return str(round(math.exp(math.log(n1) + f * (math.log(n2) - math.log(n1)))))
    return f">400 (at400 {pts[-1][1]:.4f})"

print("\n## images to thresholds (log-N interpolation of mean / min-draw curve)")
for tgt in ("WTBD", "WTBs2025", "DTU"):
    starts = [NEAREST[tgt], FARTHEST[tgt], "COCO"] + (["MIX"] if tgt == "DTU" else [])
    for start in starts:
        print(f"{tgt} {start:9s} to0.10 mean~{interp(tgt,start,0.10)} min~{interp(tgt,start,0.10,True)} | "
              f"to50%ceil({CEIL[tgt]/2:.3f}) mean~{interp(tgt,start,CEIL[tgt]/2)} min~{interp(tgt,start,CEIL[tgt]/2,True)}")

print("\n## subset boxes/bg (mean over draws)")
for tgt in ("WTBD", "WTBs2025", "DTU"):
    for n in (50, 100, 200, 400):
        rows = [r for r in recs if r["target"] == tgt and r["n"] == n and r["draw"] in (0, 1, 2)]
        # boxes identical across starts for same draw; dedupe by draw
        by = {}
        for r in rows: by[r["draw"]] = r
        print(tgt, n, "boxes", [by[d]["boxes"] for d in sorted(by)],
              "bg", [by[d].get("bg") for d in sorted(by)])

print("\n## per-class AP50 mean at n=100/400 (new runs + v8)")
for tgt in ("WTBD", "WTBs2025", "DTU"):
    starts = [NEAREST[tgt], FARTHEST[tgt], "COCO"] + (["MIX"] if tgt == "DTU" else [])
    for start in starts:
        for n in (100, 400):
            pcs = []
            for v in list(v8.values()) + list(pr.values()):
                if not (isinstance(v, dict) and v.get("target") == tgt and v.get("n_images") == n): continue
                s = v["source"] if v.get("start") == "source" else ("COCO" if v.get("start") == "coco" else v.get("start"))
                if s == start: pcs.append(v["eval"]["per_class_ap50"])
            if pcs:
                keys = pcs[0].keys()
                print(tgt, start, n, {k: round(statistics.mean([p[k] for p in pcs if k in p]), 4) for k in keys},
                      "P/R", round(statistics.mean([r["P"] for r in recs if r["target"]==tgt and r["start"]==start and r["n"]==n]),3),
                      round(statistics.mean([r["R"] for r in recs if r["target"]==tgt and r["start"]==start and r["n"]==n]),3))

json.dump(out, open(BH / "practical-route/analysis-summary.json", "w"), indent=1)
print("\nwrote analysis-summary.json")
