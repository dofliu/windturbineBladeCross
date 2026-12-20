# Practical-route LODO few-shot completion (Colab). Replicates v8 few-shot protocol exactly:
# fixed ~320 updates, batch 16, lr0 0.001, warmup ~21 updates, close_mosaic=0, val=False (last ckpt),
# nested subsets (draw seed shuffle of sorted pool), training seed = draw, imgsz 640.
# Usage: train_pr.py START:COUNT   (indices into run_order; done runs in /content/out/results.json skipped)
import os, sys, json, time, math, random
os.environ["YOLO_VERBOSE"] = "False"
from pathlib import Path
C = Path("/content"); OUT = C / "out"; OUT.mkdir(exist_ok=True)
RES = OUT / "results.json"
results = json.loads(RES.read_text()) if RES.exists() else {}
def save(): RES.write_text(json.dumps(results, ensure_ascii=False, indent=1))
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
NAMES6 = ["crack", "erosion", "coating_damage", "lightning_damage", "localized_damage", "contamination"]
MANIFESTS = json.loads((C / "manifests.json").read_text())
CKPT = {"WTBD": C / "ckpt_wtbd.pt", "WTBs2025": C / "ckpt_wtbs.pt",
        "DTU": C / "ckpt_dtu.pt", "MIX": C / "ckpt_mix.pt", "COCO": "yolo11s.pt"}
# (target, start): nearest-regime completions + full DTU-target row (nearest/farthest/COCO/mix)
COMBOS = [("WTBD", "DTU"), ("WTBs2025", "DTU"),
          ("DTU", "WTBs2025"), ("DTU", "WTBD"), ("DTU", "COCO"), ("DTU", "MIX")]
BUDGETS = [50, 100, 200, 400]

def run_order():
    order = []
    for draw in (0, 1, 2):
        for n in BUDGETS:
            for tgt, start in COMBOS:
                order.append((draw, n, tgt, start))
    return order

from ultralytics import YOLO
import torch
log("torch", torch.__version__, "cuda", torch.cuda.is_available(),
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert torch.cuda.is_available()

def eval_yaml(tgt):
    root = C / "test" / tgt
    y = root / "data.yaml"
    if not y.exists():
        y.write_text(f"train: {root}/images\nval: {root}/images\ntest: {root}/images\nnames:\n" +
                     "\n".join(f"  {i}: {nm}" for i, nm in enumerate(NAMES6)) + "\n")
    return str(y)

def evaluate(ckpt, tgt):
    m = YOLO(str(ckpt))
    r = m.val(data=eval_yaml(tgt), split="test", imgsz=640, batch=32, verbose=False, plots=False)
    per = {}
    try:
        for i, ap in enumerate(r.box.ap50):
            per[NAMES6[i] if i < len(NAMES6) else str(i)] = round(float(ap), 4)
    except Exception as e:
        per = {"err": str(e)[:80]}
    n_img = len([p for p in (C / "test" / tgt / "images").iterdir()])
    n_box = 0
    for f in (C / "test" / tgt / "labels").glob("*.txt"):
        n_box += len([l for l in f.read_text().splitlines() if l.strip()])
    return {"mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
            "P": round(float(r.box.mp), 4), "R": round(float(r.box.mr), 4),
            "per_class_ap50": per, "test_images": n_img, "test_boxes": n_box}

def run_one(draw, n, tgt, start):
    key = f"pr_{start}_to_{tgt}_n{n}_draw{draw}"
    if key in results and results[key].get("done"):
        log(key, "skip (done)"); return
    pool = list(MANIFESTS[tgt])  # sorted names, as v8
    random.Random(draw).shuffle(pool)
    sub = pool[:n]
    root = C / "ds" / key
    (root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    n_box = n_bg = 0
    repeat = max(1, math.ceil(320 / n))
    for name in sub:
        img = C / "pool" / tgt / "images" / name
        lab = C / "pool" / tgt / "labels" / (Path(name).stem + ".txt")
        lines = [l for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        n_box += len(lines); n_bg += (0 if lines else 1)
        for rep in range(repeat):
            stem = Path(name).stem if rep == 0 else f"{Path(name).stem}__rep{rep}"
            dst = root / "images" / "train" / (stem + Path(name).suffix)
            if not dst.exists():
                try: os.symlink(img, dst)
                except FileExistsError: pass
            (root / "labels" / "train" / (stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""))
    y = root / "data.yaml"
    y.write_text(f"train: {root}/images/train\nval: {root}/images/train\nnames:\n" +
                 "\n".join(f"  {i}: {nm}" for i, nm in enumerate(NAMES6)) + "\n")
    steps = math.ceil(n * repeat / 16); epochs = math.ceil(320 / steps)
    warmup = max(0.05, 21 / steps)
    t0 = time.time(); m = YOLO(str(CKPT[start]))
    m.train(data=str(y), epochs=epochs, imgsz=640, batch=16, lr0=0.001, warmup_epochs=warmup,
            close_mosaic=0, patience=0, val=False, seed=draw, deterministic=True, cache=True,
            save_period=-1, workers=4, verbose=False, plots=False,
            project=str(C / "runs"), name=key, exist_ok=True)
    last = C / "runs" / key / "weights" / "last.pt"
    ev = evaluate(last, tgt)
    results[key] = {"draw": draw, "n_images": n, "n_boxes": n_box, "n_background": n_bg,
                    "target": tgt, "start": start, "epochs": epochs, "steps_per_epoch": steps,
                    "updates": epochs * steps, "warmup_epochs": round(warmup, 3), "repeat": repeat,
                    "minutes": round((time.time() - t0) / 60, 2), "eval": ev, "done": True}
    save()
    log(key, "mAP50", ev["mAP50"], "min", results[key]["minutes"])

if __name__ == "__main__":
    a, b = (int(x) for x in sys.argv[1].split(":"))
    order = run_order()
    log("chunk", a, b, "of", len(order), "already done",
        sum(1 for v in results.values() if v.get("done")))
    for draw, n, tgt, start in order[a:a + b]:
        run_one(draw, n, tgt, start)
    save(); log("CHUNK DONE")
