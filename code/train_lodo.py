# Headless LODO yolo11s training on Colab, no Drive mount.
# Mirrors run2 notebook LODO cell: LODO_MODELS=["yolo11s"], LODO_SEEDS=[0],
# EPOCHS=100, PATIENCE=30, IMGSZ=640, BATCH yolo11s=-1 (auto), WORKERS=4,
# deterministic=True, cache=False, amp default (YOLO; amp-off was rtdetr-only).
# Usage: train_lodo.py <direction>  e.g. lodo_WTBs2025_to_WTBD
# Fresh start from pretrained yolo11s.pt; if /content/stage/last.pt exists,
# resumes from that checkpoint (segmented runs).
import os, sys, json, time, shutil, zipfile
from pathlib import Path

os.environ["YOLO_VERBOSE"] = "False"
DIRECTION = sys.argv[1] if len(sys.argv) > 1 else "lodo_WTBs2025_to_WTBD"
WORK = Path("/content")
STAGE = WORK / "stage"
ROOT = WORK / "blade_unified"
RUN_DIR = WORK / "runs" / "img640" / DIRECTION / "yolo11s_s0"

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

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
assert DIRECTION in YAMLS, f"{DIRECTION} not in yamls {list(YAMLS)}"

import torch, ultralytics
log("torch", torch.__version__, "ultralytics", ultralytics.__version__,
    "cuda", torch.cuda.is_available(),
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert torch.cuda.is_available()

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

Cls = bu.model_class("yolo11s")
last = RUN_DIR / "weights" / "last.pt"
t0 = time.time()
if (STAGE / "last.pt").exists() and not last.exists():
    (RUN_DIR / "weights").mkdir(parents=True, exist_ok=True)
    for name in ("last.pt", "best.pt"):
        if (STAGE / name).exists():
            shutil.copyfile(STAGE / name, RUN_DIR / "weights" / name)
    for name in ("results.csv", "args.yaml"):
        if (STAGE / name).exists():
            shutil.copyfile(STAGE / name, RUN_DIR / name)
    log("staged resume checkpoint from /content/stage")

if last.exists():
    ck = torch.load(last, map_location="cpu", weights_only=False)
    ta = dict(ck.get("train_args") or {})
    log("resume ckpt epoch field:", ck.get("epoch"), "| train_args epochs", ta.get("epochs"),
        "imgsz", ta.get("imgsz"), "batch", ta.get("batch"), "amp", ta.get("amp"),
        "seed", ta.get("seed"), "data", ta.get("data"))
    want = {"save_dir": str(RUN_DIR), "project": str(RUN_DIR.parent), "name": RUN_DIR.name,
            "exist_ok": True, "workers": 4, "data": str(YAMLS[DIRECTION])}
    if any(ta.get(k) != v for k, v in want.items()):
        ta.update(want); ck["train_args"] = ta
        tmp = last.with_name("last_patch.tmp"); torch.save(ck, tmp); os.replace(tmp, last)
        log("patched train_args:", want)
    del ck
    log("[resume] from", last)
    m = Cls(str(last)); m.add_callback("on_fit_epoch_end", heartbeat)
    try:
        m.train(resume=True, save_dir=str(RUN_DIR), workers=4)
    except Exception as e:
        if "nothing to resume" not in str(e):
            raise
        log("[resume] already complete")
else:
    log("[new training] yolo11s ->", RUN_DIR, "| data", YAMLS[DIRECTION])
    m = Cls("yolo11s.pt"); m.add_callback("on_fit_epoch_end", heartbeat)
    m.train(data=str(YAMLS[DIRECTION]), epochs=100, imgsz=640, batch=-1, seed=0,
            deterministic=True, patience=30, cache=False,
            project=str(RUN_DIR.parent), name=RUN_DIR.name, exist_ok=True,
            workers=4, verbose=False)

(RUN_DIR / "DONE.json").write_text(json.dumps(
    {"model": "yolo11s", "seed": 0, "imgsz": 640, "epochs": 100,
     "experiment": DIRECTION,
     "train_minutes_this_session": round((time.time() - t0) / 60, 1),
     "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
     "notebook": "headless LODO via colab CLI (run2 logic, no fix cell)"},
    ensure_ascii=False))
log("ALL DONE", RUN_DIR)
