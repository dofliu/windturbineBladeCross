# Headless yolo11n @ imgsz=1024 training on Colab, no Drive mount.
# Mirrors Drive run3_yolo11n_img1024.ipynb RUN_MAIN settings:
# MODELS=["yolo11n"], SEEDS=[0], EPOCHS=100, PATIENCE=30, IMGSZ=1024,
# BATCH_MODE="preset" (L4:12, T4:8, A100:24), EVAL_BATCH preset,
# WORKERS=4 (T4:2), deterministic=True, cache=False, data=unified.
# Output: /content/runs/img1024/main/yolo11n_s0 ; eval on
# test_all / test_WTBD / test_WTBs2025 -> baselines_img1024.{json,csv}.
# Fresh start from pretrained yolo11n.pt; if /content/stage/last.pt exists,
# resumes from that checkpoint (segmented runs).
import os, sys, json, time, shutil, zipfile
from pathlib import Path

os.environ["YOLO_VERBOSE"] = "False"
WORK = Path("/content")
STAGE = WORK / "stage"
ROOT = WORK / "blade_unified"
RUN_DIR = WORK / "runs" / "img1024" / "main" / "yolo11n_s0"
RES_DIR = WORK / "results" / "baselines_img1024"

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

if not (ROOT / ".unzipped_ok").exists():
    t = time.time()
    with zipfile.ZipFile(STAGE / "blade_unified.zip") as z:
        z.extractall(WORK)
    (ROOT / ".unzipped_ok").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"unzipped in {time.time()-t:.0f}s")
sys.path.insert(0, str(ROOT))
os.chdir(WORK)
import blade_colab_utils as bu

chk = bu.check_splits(ROOT)
assert not chk["problems"], chk["problems"][:5]
YAMLS = bu.make_yamls(ROOT, subset=0)
log("splits ok, yamls:", list(YAMLS))
assert "unified" in YAMLS

import torch, ultralytics
log("torch", torch.__version__, "ultralytics", ultralytics.__version__,
    "cuda", torch.cuda.is_available(),
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert torch.cuda.is_available()

gpu_name = torch.cuda.get_device_name(0)
if "L4" in gpu_name:
    BATCH, EVAL_BATCH, WORKERS = 12, 12, 4
elif "A100" in gpu_name:
    BATCH, EVAL_BATCH, WORKERS = 24, 16, 4
elif "T4" in gpu_name:
    BATCH, EVAL_BATCH, WORKERS = 8, 8, 2
else:
    BATCH, EVAL_BATCH, WORKERS = -1, 8, 4
log(f"GPU={gpu_name} batch={BATCH} eval_batch={EVAL_BATCH} workers={WORKERS}")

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

Cls = bu.model_class("yolo11n")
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

if last.exists() and not (RUN_DIR / "TRAIN_DONE.json").exists():
    ck = torch.load(last, map_location="cpu", weights_only=False)
    ta = dict(ck.get("train_args") or {})
    log("resume ckpt epoch field:", ck.get("epoch"), "| train_args epochs", ta.get("epochs"),
        "imgsz", ta.get("imgsz"), "batch", ta.get("batch"), "amp", ta.get("amp"),
        "seed", ta.get("seed"), "data", ta.get("data"))
    want = {"save_dir": str(RUN_DIR), "project": str(RUN_DIR.parent), "name": RUN_DIR.name,
            "exist_ok": True, "workers": WORKERS, "data": str(YAMLS["unified"])}
    if any(ta.get(k) != v for k, v in want.items()):
        ta.update(want); ck["train_args"] = ta
        tmp = last.with_name("last_patch.tmp"); torch.save(ck, tmp); os.replace(tmp, last)
        log("patched train_args:", want)
    del ck
    log("[resume] from", last)
    m = Cls(str(last)); m.add_callback("on_fit_epoch_end", heartbeat)
    try:
        m.train(resume=True, save_dir=str(RUN_DIR), workers=WORKERS)
    except Exception as e:
        if "nothing to resume" not in str(e):
            raise
        log("[resume] already complete")
elif not (RUN_DIR / "TRAIN_DONE.json").exists():
    log("[new training] yolo11n imgsz=1024 batch=", BATCH, "->", RUN_DIR, "| data", YAMLS["unified"])
    m = Cls("yolo11n.pt"); m.add_callback("on_fit_epoch_end", heartbeat)
    m.train(data=str(YAMLS["unified"]), epochs=100, imgsz=1024, batch=BATCH, seed=0,
            deterministic=True, patience=30, cache=False,
            project=str(RUN_DIR.parent), name=RUN_DIR.name, exist_ok=True,
            workers=WORKERS, verbose=False)

(RUN_DIR / "TRAIN_DONE.json").write_text(json.dumps(
    {"model": "yolo11n", "seed": 0, "imgsz": 1024, "epochs": 100,
     "experiment": "main", "batch": BATCH,
     "train_minutes_this_session": round((time.time() - t0) / 60, 1),
     "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
     "notebook": "headless run3 yolo11n img1024 via colab CLI"},
    ensure_ascii=False))
log("TRAIN DONE", RUN_DIR)

# Eval (run3 RUN_MAIN): test_all / test_WTBD / test_WTBs2025
best = RUN_DIR / "weights" / "best.pt"
RES_DIR.mkdir(parents=True, exist_ok=True)
RES_CSV = RES_DIR / "baselines_img1024.csv"
RES_JSON = RES_DIR / "baselines_img1024.json"
ENV_INFO = bu.gpu_info() | {"ultralytics": ultralytics.__version__,
                            "torch": torch.__version__,
                            "notebook": "run3_yolo11n_img1024"}
for test_name, ykey in [("test_all", "unified"),
                        ("test_WTBD", "unified_testWTBD"),
                        ("test_WTBs2025", "unified_testWTBs2025")]:
    meta = dict(experiment="main", model="yolo11n", seed=0, imgsz=1024,
                train_data="unified", test_set=test_name)
    if bu.has_result(RES_JSON, meta):
        log("[skip eval]", test_name)
        continue
    r = bu.evaluate(best, YAMLS[ykey], 1024, arch="yolo11n",
                    batch=EVAL_BATCH, tag=f"yolo11n_0_{test_name}", workers=WORKERS)
    r["env"] = ENV_INFO
    bu.append_results(RES_CSV, RES_JSON, meta, r)
    log(f"[eval] {test_name} mAP50={r['mAP50']:.3f} mAP50-95={r['mAP50_95']:.3f} "
        f"shared4={r['mAP50_shared4']:.3f}")
for f in (RES_CSV, RES_JSON):
    if f.exists():
        shutil.copyfile(f, RUN_DIR / f.name)

(RUN_DIR / "DONE.json").write_text(json.dumps(
    {"model": "yolo11n", "seed": 0, "imgsz": 1024, "epochs": 100,
     "experiment": "main", "batch": BATCH, "eval": True,
     "train_minutes_this_session": round((time.time() - t0) / 60, 1),
     "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
     "notebook": "headless run3 yolo11n img1024 via colab CLI"},
    ensure_ascii=False))
log("ALL DONE", RUN_DIR)
