# Scale-align retraining yolo11s, same config as LODO: seed0 imgsz640 100ep patience30 batch-1 workers4 deterministic cache False
# Usage: train_scale_align.py <wtbd_shrink|wtbs_crop>
import os,sys,json,time,shutil,zipfile
from pathlib import Path
os.environ["YOLO_VERBOSE"]="False"
EXP=sys.argv[1]
WORK=Path("/content"); STAGE=WORK/"stage"; ROOT=WORK/EXP
RUN_DIR=WORK/"runs"/f"scalealign_{EXP}_yolo11s_s0"
def log(*a): print(time.strftime("%H:%M:%S"),*a,flush=True)
if not (ROOT/".unzipped_ok").exists():
    with zipfile.ZipFile(STAGE/f"{EXP}.zip") as z: z.extractall(WORK)
    (ROOT/".unzipped_ok").write_text("ok"); log("unzipped",EXP)
# data.yaml has local absolute paths; rewrite to remote
(ROOT/"data.yaml").write_text(f"train: {ROOT}/images/train\nval: {ROOT}/images/val\nnames:\n  0: crack\n  1: erosion\n  2: coating_damage\n")
import torch, ultralytics
from ultralytics import YOLO
log("torch",torch.__version__,"ultralytics",ultralytics.__version__,"cuda",torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert torch.cuda.is_available()
def heartbeat(trainer):
    try:
        m=trainer.metrics or {}; g=lambda k: float(m.get(k,float("nan")))
        print(f"[HB {time.strftime('%H:%M:%S')}] epoch {trainer.epoch+1}/{trainer.epochs} mAP50={g('metrics/mAP50(B)'):.3f} mAP50-95={g('metrics/mAP50-95(B)'):.3f} P={g('metrics/precision(B)'):.3f} R={g('metrics/recall(B)'):.3f}",flush=True)
    except Exception as e: print("[HB] error",repr(e)[:120],flush=True)
last=RUN_DIR/"weights"/"last.pt"; t0=time.time()
if (STAGE/"last.pt").exists() and not last.exists():
    (RUN_DIR/"weights").mkdir(parents=True,exist_ok=True)
    for name in ("last.pt","best.pt"):
        if (STAGE/name).exists(): shutil.copyfile(STAGE/name,RUN_DIR/"weights"/name)
    for name in ("results.csv","args.yaml"):
        if (STAGE/name).exists(): shutil.copyfile(STAGE/name,RUN_DIR/name)
    log("staged resume checkpoint")
if last.exists():
    ck=torch.load(last,map_location="cpu",weights_only=False); ta=dict(ck.get("train_args") or {})
    log("resume ckpt epoch",ck.get("epoch"),"epochs",ta.get("epochs"))
    want={"save_dir":str(RUN_DIR),"project":str(RUN_DIR.parent),"name":RUN_DIR.name,"exist_ok":True,"workers":4,"data":str(ROOT/"data.yaml")}
    if any(ta.get(k)!=v for k,v in want.items()):
        ta.update(want); ck["train_args"]=ta; tmp=last.with_name("last_patch.tmp"); torch.save(ck,tmp); os.replace(tmp,last); log("patched train_args")
    del ck
    m=YOLO(str(last)); m.add_callback("on_fit_epoch_end",heartbeat)
    try: m.train(resume=True,save_dir=str(RUN_DIR),workers=4)
    except Exception as e:
        if "nothing to resume" not in str(e): raise
        log("[resume] already complete")
else:
    log("[new training] yolo11s",EXP)
    m=YOLO("yolo11s.pt"); m.add_callback("on_fit_epoch_end",heartbeat)
    m.train(data=str(ROOT/"data.yaml"),epochs=100,imgsz=640,batch=-1,seed=0,deterministic=True,patience=30,cache=False,project=str(RUN_DIR.parent),name=RUN_DIR.name,exist_ok=True,workers=4,verbose=False)
(RUN_DIR/"DONE.json").write_text(json.dumps({"model":"yolo11s","seed":0,"imgsz":640,"epochs":100,"experiment":f"scalealign_{EXP}","train_minutes_this_session":round((time.time()-t0)/60,1),"finished":time.strftime("%Y-%m-%d %H:%M:%S")}))
log("ALL DONE",RUN_DIR)
