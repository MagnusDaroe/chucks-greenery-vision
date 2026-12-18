"""The dataset folder: collecting photos from the archive and importing Roboflow exports.

dataset/images/            photos for training (copied from the archive, ≤ per_day a day)
dataset/labels/human/      human-made labels (Roboflow exports), with index.csv
dataset/labels/auto/       teacher-made labels, rewritten every round, with index.csv
dataset/test/images|labels fixed hand-annotated test set: never trained on
"""

from __future__ import annotations

import csv
import logging
import shutil
from datetime import date, datetime
from pathlib import Path

from greenery_vision.config import Settings
from greenery_vision.labels import Det, original_stem, read_labels, write_labels

log = logging.getLogger("dataset")
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def stems(folder: Path) -> set[str]:
    return {p.stem for p in folder.glob("*") if p.suffix.lower() in IMAGE_EXT} if folder.is_dir() else set()


def test_stems(s: Settings) -> set[str]:
    return stems(s.test_dir / "images")


def spread(items: list, n: int) -> list:
    """Up to n items evenly spread over the list (first and last included)."""
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def is_dark(path: Path, min_brightness: float) -> bool:
    import cv2
    small = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return small is None or float(small.mean()) < min_brightness


def collect(s: Settings, today: date | None = None) -> list[Path]:
    """Copy new photos from the archive: only finished days, ≤ per_day per day, no black photos."""
    archive = s.path(s["archive"]["images"])
    per_day = int(s["collect"].get("per_day", 4))
    min_b = float(s["collect"].get("min_brightness", 20))
    today = (today or date.today()).isoformat()
    s.images.mkdir(parents=True, exist_ok=True)
    have, test = stems(s.images), test_stems(s)
    added = []
    for day in sorted(d for d in archive.iterdir() if d.is_dir()) if archive.is_dir() else []:
        if day.name >= today:                    # today isn't finished yet
            continue
        already = [st for st in have if f"_{day.name}T" in st]
        if len(already) >= per_day:
            continue
        candidates = [p for p in sorted(day.glob("*.jpg"))
                      if p.stem not in have and p.stem not in test and not is_dark(p, min_b)]
        for p in spread(candidates, per_day - len(already)):
            shutil.copy2(p, s.images / p.name)
            added.append(s.images / p.name)
    log.info("collected %d new photo(s)", len(added))
    return added


def _export_pairs(export: Path):
    """(image, label) pairs in a Roboflow YOLO export (flat or with train/valid/test)."""
    for img in sorted(export.rglob("*")):
        if img.suffix.lower() in IMAGE_EXT and img.parent.name == "images":
            yield img, img.parent.parent / "labels" / f"{img.stem}.txt"


def _export_classes(export: Path) -> list[str] | None:
    for y in list(export.glob("data.yaml")) + list(export.glob("*/data.yaml")):
        for line in y.read_text().splitlines():
            if line.strip().startswith("names:"):
                inside = line.split(":", 1)[1].strip().strip("[]")
                if inside:
                    return [n.strip().strip("'\"") for n in inside.split(",")]
        # block style:  names:\n  0: fruit\n  1: leaf
        text = y.read_text()
        if "names:" in text:
            block = text.split("names:", 1)[1].splitlines()[1:]
            names = [l.split(":", 1)[1].strip().strip("'\"") if ":" in l else l.strip(" -'\"")
                     for l in block if l.startswith((" ", "-")) and l.strip()]
            if names:
                return names
    return None


def import_export(s: Settings, export: Path, as_test: bool = False) -> int:
    """Import a Roboflow YOLO-segmentation export as human labels (or as the test set).

    File names are mapped back to the original photo names. The photo itself is
    taken from the archive when it's there (full resolution), else from the export.
    Test photos are removed from the training images, so they can never leak in.
    """
    names = _export_classes(export)
    if names is None:
        raise SystemExit(f"{export}: no data.yaml with class names")
    try:
        remap = {i: s.classes.index(n) for i, n in enumerate(names)}
    except ValueError as e:
        raise SystemExit(f"{export}: classes {names} don't match {s.classes}") from e
    archive = s.path(s["archive"]["images"])
    img_dir = s.test_dir / "images" if as_test else s.images
    lbl_dir = s.test_dir / "labels" if as_test else s.human_labels
    img_dir.mkdir(parents=True, exist_ok=True)
    count, index = 0, []
    protected = set() if as_test else test_stems(s)
    for img, lbl in _export_pairs(export):
        stem = original_stem(img.stem)
        if stem in protected:
            log.warning("skipping %s: it's in the test set, so it can't be training data", stem)
            continue
        dets = [Det(remap[d.cls], d.poly) for d in read_labels(lbl)]
        original = next(archive.glob(f"*/{stem}.jpg"), None) if archive.is_dir() else None
        target = img_dir / f"{stem}.jpg"
        if not target.exists():
            shutil.copy2(original or img, target)
        write_labels(lbl_dir / f"{stem}.txt", dets)
        if as_test:                                   # never train on a test photo
            (s.images / f"{stem}.jpg").unlink(missing_ok=True)
            (s.human_labels / f"{stem}.txt").unlink(missing_ok=True)
            (s.auto_labels / f"{stem}.txt").unlink(missing_ok=True)
        index.append({"image": stem, "source": export.name, "imported": datetime.now().isoformat(timespec="seconds"),
                      "leaf": sum(d.cls == s.classes.index("leaf") for d in dets),
                      "fruit": sum(d.cls == s.classes.index("fruit") for d in dets)})
        count += 1
    _append_index(lbl_dir / "index.csv", index)
    log.info("imported %d labelled photo(s) from %s%s", count, export, " as TEST set" if as_test else "")
    return count


def _append_index(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def write_index(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.unlink(missing_ok=True)
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def status(s: Settings) -> dict:
    imgs, human, test = stems(s.images), {p.stem for p in s.human_labels.glob("*.txt")}, test_stems(s)
    auto = {p.stem for p in s.auto_labels.glob("*.txt")}
    return {"images": len(imgs), "human": len(imgs & human), "auto": len(imgs & auto - human),
            "unlabelled": len(imgs - human - auto), "test": len(test)}
