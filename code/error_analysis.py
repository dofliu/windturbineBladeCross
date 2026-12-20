import json
from pathlib import Path
from collections import Counter, defaultdict
import torch; torch.set_num_threads(2)
from ultralytics import YOLO
BASE=Path.home()/"workspace/<PROJECT>"; DATA=BASE/"demo/blade_unified"; OUT=BASE/"paper/cross-eval"
NAMES=["crack","erosion","coating_damage","lightning_damage","localized_damage","contamination"]
def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0
def gt_boxes(img):
    lab=DATA/"labels/test"/(img.stem+".txt"); out=[]
    if lab.exists():
        for line in lab.read_text().splitlines():
            p=line.split()
            if len(p)<5: continue
            c,x,y,w,h=int(p[0]),*map(float,p[1:5])
            out.append((c,(x-w/2,y-h/2,x+w/2,y+h/2)))  # normalized
    return out
PAIRS=[("WTBD-trained","WTBs2025",BASE/"sync/lodo_wtbd_to_wtbs2025_best_ep101_20261215.pt"),
       ("WTBs2025-trained","WTBD",BASE/"sync/lodo_wtbs2025_to_wtbd_best_ep101_20261215.pt")]
report={}
for mname,ds,mpath in PAIRS:
    imgs=[DATA/line.strip().lstrip("./") for line in (DATA/f"test_{ds}.txt").read_text().splitlines() if line.strip()]
    model=YOLO(str(mpath))
    stats=defaultdict(Counter); confusion=Counter()
    for ci in range(0,len(imgs),64):
     for r in model.predict([str(i) for i in imgs[ci:ci+64]],imgsz=640,conf=0.25,batch=2,device="cpu",verbose=False,stream=True):
         img=Path(r.path); H,W=r.orig_shape
         gts=gt_boxes(img)
         preds=[(int(c),tuple(v),float(cf)) for v,c,cf in zip(r.boxes.xyxyn.tolist(),r.boxes.cls.tolist(),r.boxes.conf.tolist())]
         used=set()
         for pc,pb,cf in sorted(preds,key=lambda t:-t[2]):
             best,bj=0.5,-1
             for j,(gc,gb) in enumerate(gts):
                 if j in used: continue
                 v=iou(pb,gb)
                 if v>=best: best,bj=v,j
             if bj>=0:
                 used.add(bj); gc=gts[bj][0]
                 if gc==pc: stats[NAMES[pc]]["tp"]+=1
                 else:
                     stats[NAMES[gc]]["fn_class_error"]+=1; stats[NAMES[pc]]["fp_class_error"]+=1
                     confusion[f"{NAMES[gc]}->{NAMES[pc]}"]+=1
             else: stats[NAMES[pc]]["fp"]+=1
         for j,(gc,gb) in enumerate(gts):
             stats[NAMES[gc]]["gt"]+=1
             if j not in used: stats[NAMES[gc]]["fn"]+=1
    report[f"{mname} on {ds} (cross)"]={"images":len(imgs),
        "per_class":{k:dict(v) for k,v in stats.items()},"confusion":dict(confusion)}
    print(mname,ds,json.dumps(report[f"{mname} on {ds} (cross)"]),flush=True)
(OUT/"error_analysis.json").write_text(json.dumps(report,indent=1))
print("DONE")
