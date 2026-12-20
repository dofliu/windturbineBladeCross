# Headless resume of rtdetr-l_s0 (epoch 70/100) on Colab, no Drive mount.
# Inputs staged in /content/stage/: blade_unified.zip, last.pt, best.pt, results.csv, args.yaml
# Mirrors run2 notebook cells 2-8 logic for the resume path only; never runs the fix cell.
import os, sys, json, time, shutil, zipfile
from pathlib import Path

os.environ["YOLO_VERBOSE"] = "False"
WORK = Path("/content")
STAGE = WORK / "stage"
ROOT = WORK / "blade_unified"
RUN_DIR = WORK / "runs" / "img640" / "main" / "rtdetr-l_s0"

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# 1) unzip dataset (skip if done)
if not (ROOT / ".unzipped_ok").exists():
    t = time.time()
    with zipfile.ZipFile(STAGE / "blade_unified.zip") as z:
        z.extractall(WORK)
    (ROOT / ".unzipped_ok").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"unzipped in {time.time()-t:.0f}s")
sys.path.insert(0, str(ROOT))
import blade_colab_utils as bu

chk = bu.check_splits(ROOT)
assert not chk["problems"], chk["problems"][:5]
YAMLS = bu.make_yamls(ROOT, subset=0)
log("splits ok, yamls:", list(YAMLS))

# 2) stage run dir from epoch-70 checkpoint (only if not already resumed further)
last = RUN_DIR / "weights" / "last.pt"
if not last.exists():
    (RUN_DIR / "weights").mkdir(parents=True, exist_ok=True)
    for name in ("last.pt", "best.pt"):
        shutil.copyfile(STAGE / name, RUN_DIR / "weights" / name)
    for name in ("results.csv", "args.yaml"):
        shutil.copyfile(STAGE / name, RUN_DIR / name)
    log("staged run dir from epoch-70 checkpoint")

# 3) verify checkpoint before spending GPU time
import torch, ultralytics
log("torch", torch.__version__, "ultralytics", ultralytics.__version__, "cuda", torch.cuda.is_available(),
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert torch.cuda.is_available()
ck = torch.load(last, map_location="cpu", weights_only=False)
ta = dict(ck.get("train_args") or {})
log("ckpt epoch field:", ck.get("epoch"), "| best_fitness:", ck.get("best_fitness"))
log("train_args: epochs", ta.get("epochs"), "imgsz", ta.get("imgsz"), "batch", ta.get("batch"),
    "amp", ta.get("amp"), "seed", ta.get("seed"), "data", ta.get("data"), "save_dir", ta.get("save_dir"))
assert ta.get("amp") is False, "AMP must stay off (NaN history)"
assert ta.get("epochs") == 100 and ta.get("imgsz") == 640 and ta.get("batch") == 8
# point data yaml at the freshly generated one if path differs
want = {"save_dir": str(RUN_DIR), "project": str(RUN_DIR.parent), "name": RUN_DIR.name,
        "exist_ok": True, "workers": 4, "data": str(YAMLS["unified"])}
if any(ta.get(k) != v for k, v in want.items()):
    ta.update(want); ck["train_args"] = ta
    tmp = last.with_name("last_patch.tmp"); torch.save(ck, tmp); os.replace(tmp, last)
    log("patched train_args:", want)
del ck

rows = (RUN_DIR / "results.csv").read_text().strip().splitlines()
log("results.csv rows (incl header):", len(rows), "| last:", rows[-1][:60])

# 4) resume
def heartbeat(trainer):
    try:
        m = trainer.metrics or {}
        g = lambda k: float(m.get(k, float("nan")))
        ep = trainer.epoch + 1
        print(f"[HB {time.strftime('%H:%M:%S')}] epoch {ep}/{trainer.epochs} "
              f"mAP50={g('metrics/mAP50(B)'):.3f} mAP50-95={g('metrics/mAP50-95(B)'):.3f} "
              f"P={g('metrics/precision(B)'):.3f} R={g('metrics/recall(B)'):.3f}", flush=True)
    except Exception as e:
        print("[HB] error", repr(e)[:120], flush=True)

Cls = bu.model_class("rtdetr-l")
log("[resume] from", last)
m = Cls(str(last))
m.add_callback("on_fit_epoch_end", heartbeat)
t0 = time.time()
try:
    m.train(resume=True, save_dir=str(RUN_DIR), workers=4)
except Exception as e:
    if "nothing to resume" not in str(e):
        raise
    log("[resume] already complete")
(RUN_DIR / "DONE.json").write_text(json.dumps(
    {"model": "rtdetr-l", "seed": 0, "imgsz": 640, "epochs": 100,
     "train_minutes_this_session": round((time.time() - t0) / 60, 1),
     "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
     "notebook": "headless resume via colab CLI (run2 logic, no fix cell)"}, ensure_ascii=False))
log("ALL DONE", RUN_DIR)
