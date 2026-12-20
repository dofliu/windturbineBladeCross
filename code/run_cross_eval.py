import json, os, time
from pathlib import Path
from ultralytics import YOLO

BASE = Path.home()/"workspace/<PROJECT>"
DATA = BASE/"demo/blade_unified"
OUT = BASE/"paper/cross-eval"
NAMES = {0:"crack",1:"erosion",2:"coating_damage",3:"lightning_damage",4:"localized_damage",5:"contamination"}

# data yamls for each test subset (paths absolute via list files already relative; use path key)
for ds in ["WTBD","WTBs2025"]:
    (OUT/f"data_test_{ds}.yaml").write_text(
        f"path: {DATA}\ntrain: test_{ds}.txt\nval: test_{ds}.txt\ntest: test_{ds}.txt\nnames:\n" +
        "".join(f"  {k}: {v}\n" for k,v in NAMES.items()))

MODELS = {
# WTBD done
 "WTBs2025-trained": BASE/"sync/lodo_wtbs2025_to_wtbd_best_ep101_20261215.pt",
}
results=[]
for mname, mpath in MODELS.items():
    model = YOLO(str(mpath))
    for ds in ["WTBD","WTBs2025"]:
        t0=time.time()
        r = model.val(data=str(OUT/f"data_test_{ds}.yaml"), split="test", imgsz=640,
                      batch=8, device="cpu", workers=2, verbose=False, plots=False,
                      project=str(OUT/"runs"), name=f"{mname}_on_{ds}", exist_ok=True)
        per={}
        try:
            for i,c in enumerate(r.box.ap_class_index):
                per[NAMES[int(c)]]={"ap50":float(r.box.ap50[i]),"ap":float(r.box.ap[i]),
                                    "p":float(r.box.p[i]),"r":float(r.box.r[i])}
        except Exception as e:
            per={"error":str(e)}
        row={"model":mname,"test_set":ds,
             "domain":"in-domain" if mname.startswith(ds) else "cross-domain",
             "map50":float(r.box.map50),"map50_95":float(r.box.map),
             "precision":float(r.box.mp),"recall":float(r.box.mr),
             "per_class":per,"seconds":round(time.time()-t0,1)}
        results.append(row); print(json.dumps(row),flush=True)
(OUT/"cross_eval_raw.json").write_text(json.dumps(results,indent=1))
print("DONE")
