"""Building a round's training set, training the student, scoring on the test set."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
from pathlib import Path

from greenery_vision.config import Settings
from greenery_vision.dataset import IMAGE_EXT, stems, test_stems

log = logging.getLogger("training")


def training_items(s: Settings, seed: int) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """(image, label) pairs for train and val. Human labels win over automatic ones.

    Test photos are excluded here as well, whatever else happened.
    """
    test = test_stems(s)
    own = []
    for stem in sorted(stems(s.images) - test):
        for folder in (s.human_labels, s.auto_labels):
            label = folder / f"{stem}.txt"
            if label.exists():
                own.append((s.images / f"{stem}.jpg", label, folder == s.human_labels))
                break
    rng = random.Random(seed)
    human = [x for x in own if x[2]]
    pool = human if len(human) >= 4 else own          # validate on human labels when there are some
    n_val = max(1, round(len(pool) * float(s["student"].get("val_fraction", 0.1)))) if len(own) > 3 else 0
    val = set(rng.sample([x[0] for x in pool], min(n_val, len(pool))))
    train = [(i, l) for i, l, _ in own if i not in val]
    val_items = [(i, l) for i, l, _ in own if i in val]

    replay = s.path(s["replay"].get("dir", "dataset/replay"))
    count = int(s["replay"].get("count", 0))
    if replay.is_dir() and count:
        pairs = [(p, p.parent.parent / "labels" / f"{p.stem}.txt") for p in replay.rglob("*")
                 if p.suffix.lower() in IMAGE_EXT and p.parent.name == "images"]
        pairs = [x for x in pairs if x[1].exists()]
        train += rng.sample(pairs, min(count, len(pairs)))
    return train, val_items


def build_round_data(s: Settings, round_dir: Path, seed: int) -> Path:
    """rounds/NNN/data/{train,val}/{images,labels}: symlinked photos, copied labels (= what was used)."""
    train, val = training_items(s, seed)
    data = round_dir / "data"
    for split, items in (("train", train), ("val", val)):
        for i, (image, label) in enumerate(items):
            name = image.stem if image.is_relative_to(s.images) else f"replay_{i:05d}_{image.stem}"
            (data / split / "images").mkdir(parents=True, exist_ok=True)
            link = data / split / "images" / f"{name}{image.suffix}"
            if not link.exists():
                os.symlink(image.resolve(), link)
            (data / split / "labels").mkdir(parents=True, exist_ok=True)
            shutil.copy2(label, data / split / "labels" / f"{name}.txt")
    yaml = data / "data.yaml"
    yaml.write_text(f"path: {data}\ntrain: train/images\nval: {'val' if val else 'train'}/images\n"
                    f"names: {s.classes}\n")
    log.info("round data: %d train, %d val photo(s)", len(train), len(val))
    return yaml


def train_student(s: Settings, data_yaml: Path, round_dir: Path) -> Path:
    from ultralytics import YOLO
    st = s["student"]
    model = YOLO(str(s.path(st["base"])))
    model.train(data=str(data_yaml), epochs=int(st.get("epochs", 20)), batch=int(st.get("batch", 2)),
                imgsz=int(st.get("imgsz", 640)), patience=int(st.get("patience", 8)),
                device="cpu", workers=0, cache=False, plots=False, amp=False, verbose=False,
                project=str(round_dir.resolve()), name="train", exist_ok=True,
                optimizer=st.get("optimizer", "AdamW"), lr0=float(st.get("lr0", 0.0002)),
                lrf=float(st.get("lrf", 0.5)), warmup_epochs=float(st.get("warmup_epochs", 0)),
                warmup_bias_lr=float(st.get("warmup_bias_lr", 0.0)))
    use = st.get("use", "last")
    return round_dir / "train" / "weights" / f"{'best' if use == 'best' else 'last'}.pt"


def test_hash(s: Settings) -> str | None:
    labels = sorted((s.test_dir / "labels").glob("*.txt"))
    if not labels:
        return None
    h = hashlib.sha1()
    for p in labels:
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:12]


def score(s: Settings, weights: Path, out: Path, name: str) -> dict:
    """Segmentation scores on the fixed test set."""
    from ultralytics import YOLO
    yaml = out / "test.yaml"
    yaml.write_text(f"path: {s.test_dir}\ntrain: images\nval: images\nnames: {s.classes}\n")
    m = YOLO(str(weights)).val(data=str(yaml), imgsz=int(s["student"].get("imgsz", 640)), batch=2,
                               device="cpu", plots=False, verbose=False, project=str(out.resolve()), name=name,
                               exist_ok=True)
    result = {"seg_map50_95": round(float(m.seg.map), 4), "seg_map50": round(float(m.seg.map50), 4),
              "box_map50": round(float(m.box.map50), 4)}
    for i, c in enumerate(getattr(m, "ap_class_index", [])):
        result[f"{s.classes[int(c)]}_seg_map50"] = round(float(m.seg.ap50[i]), 4)
    return result


def teacher_info(s: Settings) -> dict:
    p = s.models / "teacher.json"
    return json.loads(p.read_text()) if p.exists() else {}
