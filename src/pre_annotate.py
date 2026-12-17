"""Pre-annotate photos with a trained model, for correcting in Roboflow.

    python pre_annotate.py MODEL.pt PHOTO_DIR OUT_DIR [--skip DIR] [--per-day 4] [--conf 0.35]

Writes OUT_DIR/images/*.jpg + OUT_DIR/labels/*.txt (YOLO segmentation polygons)
+ OUT_DIR/data.yaml. Upload the whole OUT_DIR folder to Roboflow: it pairs each
image with its label file, so every photo arrives already outlined.
Skips black photos and anything already in --skip (e.g. the 24 annotated ones),
and keeps at most --per-day photos per day, spread over the day, so the set
isn't full of near-identical frames.
"""
import argparse, re, shutil
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("photos", type=Path); p.add_argument("out", type=Path)
p.add_argument("--skip", type=Path, action="append", default=[])
p.add_argument("--per-day", type=int, default=4)
p.add_argument("--conf", type=float, default=0.35)
a = p.parse_args()

skip = {f.name for d in a.skip for f in d.glob("*.jpg")}
by_day = defaultdict(list)
for f in sorted(a.photos.glob("*.jpg")):
    m = re.search(r"_(\d{4}-\d{2}-\d{2})T", f.name)
    if f.name in skip or not m:
        continue
    small = cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if small is None or small.mean() < 20:          # black: lamp off
        print("skip (dark)", f.name)
        continue
    by_day[m[1]].append(f)
chosen = []
for day, files in sorted(by_day.items()):
    idx = np.linspace(0, len(files) - 1, min(a.per_day, len(files))).round().astype(int)
    chosen += [files[i] for i in sorted(set(idx))]

model = YOLO(a.model)
names = model.names                                  # {0: 'fruit', 1: 'leaf'}
(a.out / "images").mkdir(parents=True, exist_ok=True)
(a.out / "labels").mkdir(parents=True, exist_ok=True)
totals = defaultdict(int)
for f in chosen:
    r = model.predict(str(f), imgsz=640, conf=a.conf, retina_masks=True, verbose=False)[0]
    lines = []
    if r.masks is not None:
        h, w = r.orig_shape
        for poly, c in zip(r.masks.xy, r.boxes.cls.int().tolist()):
            if len(poly) < 3:
                continue
            simple = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 2.0, True).reshape(-1, 2)
            if len(simple) < 3:
                continue
            xy = (simple / [w, h]).clip(0, 1).ravel()
            lines.append(f"{c} " + " ".join(f"{v:.5f}" for v in xy))
            totals[names[c]] += 1
    shutil.copy(f, a.out / "images" / f.name)
    (a.out / "labels" / f"{f.stem}.txt").write_text("\n".join(lines) + "\n")
(a.out / "data.yaml").write_text(
    f"nc: {len(names)}\nnames: {[names[i] for i in sorted(names)]}\n"
    "train: images\nval: images\n")
print(f"{len(chosen)} photos pre-annotated -> {a.out}  ({dict(totals)})")
