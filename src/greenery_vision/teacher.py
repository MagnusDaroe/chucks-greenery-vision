"""The teacher: labels photos, checks its labels against neighbouring frames.

Needs ultralytics (imported only when used, so the tests run without it).
"""

from __future__ import annotations

import logging
from pathlib import Path

from greenery_vision.config import Settings
from greenery_vision.dataset import stems, test_stems, write_index
from greenery_vision.labels import Det, camera_of, confirmed, taken_minutes, write_labels

log = logging.getLogger("teacher")


class Predictor:
    def __init__(self, weights: Path, imgsz: int = 640):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.cache: dict[tuple[Path, float], list[Det]] = {}

    def __call__(self, image: Path, conf: float) -> list[Det]:
        key = (image, conf)
        if key not in self.cache:
            self.cache[key] = self._predict(image, conf)
        return self.cache[key]

    def _predict(self, image: Path, conf: float) -> list[Det]:
        import cv2
        import numpy as np
        r = self.model.predict(str(image), imgsz=self.imgsz, conf=conf, retina_masks=True,
                               device="cpu", verbose=False)[0]
        dets = []
        if r.masks is None:
            return dets
        h, w = r.orig_shape
        for poly, c, p in zip(r.masks.xy, r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            if len(poly) < 3:
                continue
            simple = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 2.0, True).reshape(-1, 2)
            if len(simple) >= 3:
                dets.append(Det(c, [(float(x) / w, float(y) / h) for x, y in simple], conf=float(p)))
        return dets


def neighbours(stem: str, archive: Path, window: int, limit: int) -> list[Path]:
    """Archive photos from the same camera and day, closest in time first (not the photo itself)."""
    when = taken_minutes(stem)
    if when is None or not archive.is_dir():
        return []
    day, minute = when
    found = []
    for p in (archive / day).glob(f"{camera_of(stem)}_*.jpg"):
        t = taken_minutes(p.stem)
        if p.stem != stem and t and abs(t[1] - minute) <= window:
            found.append((abs(t[1] - minute), p))
    return [p for _, p in sorted(found)[:limit]]


def auto_label(s: Settings, predict: Predictor, round_name: str) -> dict:
    """Rewrite dataset/labels/auto for every training photo without human labels."""
    from greenery_vision.dataset import is_dark
    t, f = s["teacher"], s["filter"]
    conf, window = float(t.get("conf", 0.5)), int(f.get("window_minutes", 90))
    limit, min_iou = int(f.get("max_neighbours", 2)), float(f.get("min_iou", 0.3))
    conf_alone = float(f.get("conf_alone", 0.6))
    min_b = float(s["collect"].get("min_brightness", 20))
    archive = s.path(s["archive"]["images"])
    human = {p.stem for p in s.human_labels.glob("*.txt")}
    todo = sorted(stems(s.images) - human - test_stems(s))
    s.auto_labels.mkdir(parents=True, exist_ok=True)
    for old in s.auto_labels.glob("*.txt"):          # labels from the previous teacher
        old.unlink()
    rows, kept_total, dropped_total = [], 0, 0
    for stem in todo:
        image = s.images / f"{stem}.jpg"
        dets = predict(image, conf)
        nb = [p for p in neighbours(stem, archive, window, limit) if not is_dark(p, min_b)]
        frames = [predict(p, conf * 0.6) for p in nb]       # neighbours: a bit more lenient
        if frames:
            kept = [d for d in dets if confirmed(d, frames, min_iou)]
        else:
            kept = [d for d in dets if d.conf >= conf_alone]
        write_labels(s.auto_labels / f"{stem}.txt", kept)
        kept_total += len(kept); dropped_total += len(dets) - len(kept)
        rows.append({"image": stem, "round": round_name, "neighbours": len(frames),
                     "kept": len(kept), "dropped": len(dets) - len(kept),
                     "leaf": sum(d.cls == s.classes.index("leaf") for d in kept),
                     "fruit": sum(d.cls == s.classes.index("fruit") for d in kept),
                     "mean_conf": round(sum(d.conf for d in kept) / len(kept), 3) if kept else 0})
    write_index(s.auto_labels / "index.csv", rows)
    log.info("auto-labelled %d photo(s): kept %d detections, dropped %d unconfirmed",
             len(todo), kept_total, dropped_total)
    return {"photos": len(todo), "kept": kept_total, "dropped": dropped_total, "rows": rows}


def pack_for_correction(s: Settings, predict: Predictor, rows: list[dict],
                        student: Predictor | None, out: Path) -> list[str]:
    """The photos the teacher is least sure about, pre-annotated, as a Roboflow upload folder."""
    c = s["correct"]
    n, label_conf = int(c.get("count", 5)), float(c.get("label_conf", 0.35))
    scored = []
    for row in rows:
        image = s.images / f"{row['image']}.jpg"
        unsure = [d for d in predict(image, 0.2) if d.conf < 0.5]
        score = len(unsure) + int(row["dropped"])
        if student is not None:
            score += abs(len(student(image, 0.5)) - len(predict(image, 0.5)))
        scored.append((score, row["image"]))
    chosen = [stem for _, stem in sorted(scored, reverse=True)[:n]]
    for stem in chosen:
        image = s.images / f"{stem}.jpg"
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "images" / image.name).write_bytes(image.read_bytes())
        write_labels(out / "labels" / f"{stem}.txt", predict(image, label_conf))
    if chosen:
        (out / "data.yaml").write_text(f"nc: {len(s.classes)}\nnames: {s.classes}\ntrain: images\nval: images\n")
    log.info("packed %d photo(s) for correction in %s", len(chosen), out)
    return chosen
