"""Count leaves and fruit on every archived photo with the current teacher model.

The result is results/counts.csv, one row per photo, read by the website. Each row
records the model that counted it: when a better model is promoted, every photo is
counted again, so the whole history always comes from the best model so far.

Needs ultralytics (imported only when used, so the tests run without it).
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from greenery_vision.config import Settings
from greenery_vision.labels import camera_of

log = logging.getLogger("count")

FIELDS = ["photo", "taken", "camera", "kind", "leaves", "fruit", "leaf_area_pct", "model", "counted"]
AREA_W, AREA_H = 432, 518      # leaf area is measured on a small canvas: plenty for a percentage


def counts_path(s: Settings) -> Path:
    return s.root / "results" / "counts.csv"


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


def measure(model, image: Path, conf: float, imgsz: int, classes: list[str]) -> dict:
    import cv2
    import numpy as np
    r = model.predict(str(image), imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
    leaf, fruit = classes.index("leaf"), classes.index("fruit")
    cls = r.boxes.cls.int().tolist() if r.boxes is not None else []
    canvas = np.zeros((AREA_H, AREA_W), np.uint8)
    if r.masks is not None:
        for poly, c in zip(r.masks.xyn, cls):
            if c == leaf and len(poly) >= 3:
                pts = (poly * [AREA_W, AREA_H]).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(canvas, [pts], 1)        # union: overlapping leaves count once
    return {"leaves": cls.count(leaf), "fruit": cls.count(fruit),
            "leaf_area_pct": f"{100 * canvas.mean():.2f}"}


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
    photos = {f"{p.parent.name}/{p.name}": p for p in sorted(archive.glob("*/*.jpg"))}
    rows = {k: v for k, v in rows.items() if k in photos}      # photos deleted from the archive
    todo = [k for k in photos if k not in rows]
    if not todo:
        log.info("nothing new to count (model %s, %d photos)", current, len(rows))
        return {"model": current, "counted": 0, "total": len(rows)}

    from ultralytics import YOLO
    model = YOLO(str(s.teacher))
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
            row.update(measure(model, photos[key], conf, imgsz, s.classes))
        rows[key] = row
        if i % 25 == 0:                     # the website sees progress during a long recount
            write_counts(out, rows)
            log.info("counted %d/%d", i, len(todo))
    write_counts(out, rows)
    log.info("counted %d photos with %s (%d in total)", len(todo), current, len(rows))
    return {"model": current, "counted": len(todo), "total": len(rows)}
