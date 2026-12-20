# Cross-Dataset Collapse in Wind Turbine Blade Damage Detection — Reproducibility Package

Anonymised for peer review. Code, split manifests, label map, configurations and
result tables supporting the manuscript. No third-party images or annotations are
redistributed.

## Contents
- `code/` training, cross-evaluation, figure and practical-route scripts
- `data/` split manifest (8,531 images), split summary, unified label map
- `configs/` dataset and example training configuration
- `results/` cross-evaluation, bootstrap CIs, supplementary experiments,
  practical-route (leave-one-domain-out commissioning) results

## Datasets (obtain from original sources)
- WTBD (Ji et al.) — CC BY 4.0
- WTBs2025 (Zhang et al.) — CC BY 4.0
- DTU Drone Inspection (Mendeley DOI 10.17632/hd96prn3nc.2) — CC BY-NC 3.0;
  not redistributed here; use for non-commercial research only.
- Blade30 (Yang et al.) — obtain from original source.

## Reproduction outline
1. Download datasets above; build unified layout using `data/split_manifest_unified.csv`
   and `data/label_map.json`.
2. Train per-domain models with `code/train_*.py` (YOLO11, imgsz 640 unless noted).
3. Cross-evaluate with `code/run_cross_eval.py`; compare against `results/`.
4. Practical-route protocol: `code/train_practical_route.py` +
   `code/analyze_practical_route.py`.

## Licence
Code: MIT (see LICENSE). Result tables/manifests: CC BY 4.0.
Third-party datasets retain their original licences.
