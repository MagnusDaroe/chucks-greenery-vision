"""Count leaves and fruit on every archived photo with the current teacher model.

The results, read by the website:
  results/counts.csv              one row per photo: leaves, fruit, leaf area, which model
  results/outlines/<day>/<photo>.txt   the outlines themselves (YOLO polygon format, so they
                                  can also be uploaded to Roboflow as pre-annotations)
  results/calibration.json        how the model's counts compare with the hand-labelled
                                  test set: turns "leaves counted" into "leaves estimated"
Each row records the model that counted it: when a better model is promoted, every photo
is counted again, so the whole history always comes from the best model so far.

Needs ultralytics (imported only when used, so the tests run without it).
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from greenery_vision.config import Settings
from greenery_vision.labels import Det, camera_of, read_labels, write_labels

log = logging.getLogger("count")

FIELDS = ["photo", "taken", "camera", "kind", "leaves", "fruit", "leaf_area_pct", "model", "counted"]
AREA_W, AREA_H = 432, 518      # leaf area is measured on a small canvas: plenty for a percentage


def counts_path(s: Settings) -> Path:
    return s.root / "results" / "counts.csv"


def outline_path(s: Settings, photo_key: str) -> Path:
    """'2026-12-14/cam1_x.jpg' → results/outlines/2026-12-14/cam1_x.txt"""
    return s.root / "results" / "outlines" / Path(photo_key).with_suffix(".txt")


def calibration_path(s: Settings) -> Path:
    return s.root / "results" / "calibration.json"


@contextmanager
def vision_lock(s: Settings, wait: bool):
    """One heavy job at a time (round or count): two models in memory would not fit."""
    s.root.mkdir(parents=True, exist_ok=True)
    with (s.root / ".vision.lock").open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def model_id(s: Settings) -> str:
    """Short hash of the teacher weights, plus where they came from, e.g. 'r003-1a2b3c4d'."""
    from greenery_vision.training import teacher_info
    h = hashlib.sha256(s.teacher.read_bytes()).hexdigest()[:8]
    info = teacher_info(s)
    origin = f"r{int(info['round']):03d}" if info.get("round") else Path(info.get("source", "initial")).stem
    return f"{origin}-{h}"


def parse_photo(path: Path) -> dict | None:
    """cam1_timelapse_2026-12-14T07-00-01.jpg → camera, kind, taken."""
    parts = path.stem.split("_")
    if len(parts) < 3:
        return None
    try:
        taken = datetime.strptime(parts[-1], "%Y-%m-%dT%H-%M-%S")
    except ValueError:
        return None
    return {"camera": camera_of(path.stem), "kind": "_".join(parts[1:-1]), "taken": taken}


def read_counts(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {r["photo"]: r for r in csv.DictReader(f)}


def write_counts(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for key in sorted(rows, key=lambda k: (rows[k]["taken"], k)):
            w.writerow({k: rows[key].get(k, "") for k in FIELDS})
    os.replace(tmp, path)             # the website never sees a half-written file


def measure(model, image: Path, conf: float, imgsz: int, classes: list[str]) -> tuple[dict, list[Det]]:
    """Counts + leaf area for one photo, and the outlines (simplified, normalised 0-1)."""
    import cv2
    import numpy as np
    r = model.predict(str(image), imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
    leaf, fruit = classes.index("leaf"), classes.index("fruit")
    cls = r.boxes.cls.int().tolist() if r.boxes is not None else []
    canvas = np.zeros((AREA_H, AREA_W), np.uint8)
    dets = []
    if r.masks is not None:
        h, w = r.orig_shape
        for poly, c in zip(r.masks.xy, cls):
            if len(poly) < 3:
                continue
            simple = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 2.0, True).reshape(-1, 2)
            if len(simple) >= 3:
                dets.append(Det(c, [(float(x) / w, float(y) / h) for x, y in simple]))
            if c == leaf:
                pts = (poly / [w, h] * [AREA_W, AREA_H]).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(canvas, [pts], 1)        # union: overlapping leaves count once
    return ({"leaves": cls.count(leaf), "fruit": cls.count(fruit),
             "leaf_area_pct": f"{100 * canvas.mean():.2f}"}, dets)


def calibrate(s: Settings, model, current: str, conf: float, imgsz: int) -> dict | None:
    """Compare the model's counts with the hand-labelled test set.

    factor = real leaves / counted leaves, summed over the test photos. It corrects both
    missed leaves (factor > 1) and false detections (factor < 1). low/high = the lowest and
    highest factor of a single test photo: the spread you can expect on one photo.
    """
    images = sorted((s.test_dir / "images").glob("*.jpg"))
    if not images:
        return None
    rows = []
    for img in images:
        counted, _ = measure(model, img, conf, imgsz, s.classes)
        real = read_labels(s.test_dir / "labels" / f"{img.stem}.txt")
        rows.append({"photo": img.stem,
                     "leaves_counted": counted["leaves"], "fruit_counted": counted["fruit"],
                     "leaves_real": sum(d.cls == s.classes.index("leaf") for d in real),
                     "fruit_real": sum(d.cls == s.classes.index("fruit") for d in real)})
    result = {"model": current, "conf": conf, "photos": len(rows), "per_photo": rows}
    for kind in ("leaves", "fruit"):
        counted = sum(r[f"{kind}_counted"] for r in rows)
        real = sum(r[f"{kind}_real"] for r in rows)
        ratios = [r[f"{kind}_real"] / r[f"{kind}_counted"] for r in rows if r[f"{kind}_counted"]]
        result[kind] = {"counted": counted, "real": real,
                        "factor": round(real / counted, 3) if counted else None,
                        "low": round(min(ratios), 3) if ratios else None,
                        "high": round(max(ratios), 3) if ratios else None,
                        "reliable": real >= 50}        # 9 fruit in the test set: too few to correct with
    path = calibration_path(s)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, path)
    log.info("calibration on %d test photos: leaves x%s (%s-%s)", len(rows),
             result["leaves"]["factor"], result["leaves"]["low"], result["leaves"]["high"])
    return result


def count(s: Settings, recount: bool = False) -> dict:
    """Count every archived photo not yet counted by the current teacher."""
    from greenery_vision.dataset import is_dark
    from greenery_vision.loop import ensure_teacher
    ensure_teacher(s)
    c = s["count"]
    conf = float(c.get("conf", s["teacher"].get("conf", 0.5)))
    imgsz = int(c.get("imgsz", s["teacher"].get("imgsz", 640)))
    min_b = float(s["collect"].get("min_brightness", 20))
    archive = s.path(s["archive"]["images"])
    out = counts_path(s)

    current = model_id(s)
    rows = read_counts(out)
    if recount or any(r["model"] != current for r in rows.values()):
        if rows:
            log.info("new model %s: counting all %d photos again", current, len(rows))
        rows = {}
        calibration_path(s).unlink(missing_ok=True)
    photos = {f"{p.parent.name}/{p.name}": p for p in sorted(archive.glob("*/*.jpg"))}
    rows = {k: v for k, v in rows.items() if k in photos}      # photos deleted from the archive
    todo = [k for k in photos if k not in rows
            or (rows[k]["leaves"] != "" and not outline_path(s, k).exists())]   # counted before outlines were kept
    cal = calibration_path(s)
    stale_cal = (s.test_dir / "images").is_dir() and (
        not cal.exists() or json.loads(cal.read_text()).get("model") != current)
    if not todo and not stale_cal:
        log.info("nothing new to count (model %s, %d photos)", current, len(rows))
        return {"model": current, "counted": 0, "total": len(rows)}

    from ultralytics import YOLO
    model = YOLO(str(s.teacher))
    classes = s.root / "results" / "outlines" / "classes.json"     # class id → name, for the website
    classes.parent.mkdir(parents=True, exist_ok=True)
    classes.write_text(json.dumps(s.classes))
    if stale_cal:
        calibrate(s, model, current, conf, imgsz)
    now = datetime.now().isoformat(timespec="seconds")
    for i, key in enumerate(todo, 1):
        meta = parse_photo(photos[key])
        if meta is None:
            continue
        row = {"photo": key, "taken": meta["taken"].isoformat(), "camera": meta["camera"],
               "kind": meta["kind"], "model": current, "counted": now}
        if is_dark(photos[key], min_b):
            row.update(leaves="", fruit="", leaf_area_pct="")      # lamp off: nothing to count
        else:
            counted, dets = measure(model, photos[key], conf, imgsz, s.classes)
            row.update(counted)
            write_labels(outline_path(s, key), dets)
        rows[key] = row
        if i % 25 == 0:                     # the website sees progress during a long recount
            write_counts(out, rows)
            log.info("counted %d/%d", i, len(todo))
    write_counts(out, rows)
    log.info("counted %d photos with %s (%d in total)", len(todo), current, len(rows))
    return {"model": current, "counted": len(todo), "total": len(rows)}
