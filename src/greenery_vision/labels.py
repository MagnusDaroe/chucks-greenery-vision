"""YOLO segmentation label files and a few geometry helpers. No numpy needed.

A label line:  <class> x1 y1 x2 y2 ...   (polygon, normalised 0..1)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Det:
    cls: int
    poly: list[tuple[float, float]]          # normalised
    conf: float = 1.0
    box: tuple[float, float, float, float] = field(init=False)   # x1 y1 x2 y2, normalised

    def __post_init__(self):
        xs = [x for x, _ in self.poly]; ys = [y for _, y in self.poly]
        self.box = (min(xs), min(ys), max(xs), max(ys))


def read_labels(path: Path) -> list[Det]:
    dets = []
    if not path.exists():
        return dets
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 7 or (len(v) - 1) % 2:
            continue
        xy = [float(x) for x in v[1:]]
        dets.append(Det(int(v[0]), list(zip(xy[::2], xy[1::2]))))
    return dets


def write_labels(path: Path, dets: list[Det]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{d.cls} " + " ".join(f"{min(max(c, 0.0), 1.0):.5f}" for xy in d.poly for c in xy)
             for d in dets if len(d.poly) >= 3]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def confirmed(det: Det, neighbours: list[list[Det]], min_iou: float) -> bool:
    """True if any neighbouring frame has a detection of the same class overlapping this one."""
    return any(n.cls == det.cls and box_iou(det.box, n.box) >= min_iou
               for frame in neighbours for n in frame)


# --- photo names: cam1_<kind>[_<plant>]_2026-12-13T08-00-00(-1).jpg
_TS = re.compile(r"_(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})(?:-\d+)?$")
_ROBOFLOW = re.compile(r"^(?P<stem>.+)_(?:jpg|jpeg|png)\.rf\.[0-9a-zA-Z]+$")


def original_stem(stem: str) -> str:
    """Roboflow renames 'x.jpg' to 'x_jpg.rf.<hash>.jpg'; give back 'x'."""
    m = _ROBOFLOW.match(stem)
    return m["stem"] if m else stem


def taken_minutes(stem: str) -> tuple[str, int] | None:
    """('2026-12-13', minutes since midnight) from a photo name, or None."""
    m = _TS.search(stem)
    if not m:
        return None
    return m[1], int(m[2]) * 60 + int(m[3])


def camera_of(stem: str) -> str:
    return stem.split("_", 1)[0]
