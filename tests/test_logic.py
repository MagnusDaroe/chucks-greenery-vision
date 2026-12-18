"""Tests that need no model and no ultralytics:  python3 -m unittest discover tests"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from greenery_vision.config import load_settings  # noqa: E402
from greenery_vision import dataset, training  # noqa: E402
from greenery_vision.labels import (Det, box_iou, confirmed, original_stem, read_labels,  # noqa: E402
                                    taken_minutes, write_labels)
from greenery_vision.teacher import neighbours  # noqa: E402

SQUARE = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)]


def settings(root: Path, extra: str = ""):
    (root / "config.toml").write_text(
        'classes = ["fruit", "leaf"]\n[archive]\nimages = "archive"\n[collect]\nper_day = 2\n'
        'min_brightness = 0\n[student]\nval_fraction = 0.25\n' + extra)
    return load_settings(root / "config.toml", root)


class LabelTests(unittest.TestCase):
    def test_roundtrip_and_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.txt"
            write_labels(p, [Det(1, SQUARE), Det(0, [(0.5, 0.5), (0.6, 0.5)])])   # 2-point poly dropped
            dets = read_labels(p)
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0].cls, 1)
            self.assertEqual(dets[0].box, (0.1, 0.1, 0.3, 0.3))

    def test_iou_and_confirmation(self):
        a = Det(1, SQUARE)
        moved = Det(1, [(x + 0.05, y) for x, y in SQUARE])
        self.assertAlmostEqual(box_iou(a.box, a.box), 1.0)
        self.assertTrue(confirmed(a, [[moved]], 0.3))
        self.assertFalse(confirmed(a, [[Det(0, SQUARE)]], 0.3))                  # other class
        self.assertFalse(confirmed(a, [[Det(1, [(x + 0.5, y) for x, y in SQUARE])]], 0.3))
        self.assertFalse(confirmed(a, [], 0.3))

    def test_names(self):
        self.assertEqual(original_stem("cam1_health_2026-12-14T08-00-01_jpg.rf.a1B2c3"),
                         "cam1_health_2026-12-14T08-00-01")
        self.assertEqual(original_stem("cam1_health_2026-12-14T08-00-01"), "cam1_health_2026-12-14T08-00-01")
        self.assertEqual(taken_minutes("cam1_timelapse_2026-12-14T08-30-01"), ("2026-12-14", 510))
        self.assertEqual(taken_minutes("cam1_before-watering_chili_2026-12-14T07-00-00-1"), ("2026-12-14", 420))
        self.assertIsNone(taken_minutes("weird"))


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.s = settings(self.root)
        for day, hours in (("2026-12-13", range(6, 18)), ("2026-12-14", range(6, 18)), ("2026-12-15", [8])):
            (self.root / "archive" / day).mkdir(parents=True)
            for h in hours:
                (self.root / "archive" / day / f"cam1_timelapse_{day}T{h:02d}-00-01.jpg").write_bytes(b"x")

    def tearDown(self):
        self.tmp.cleanup()

    def test_spread(self):
        self.assertEqual(dataset.spread(list(range(12)), 4), [0, 4, 7, 11])
        self.assertEqual(dataset.spread([1, 2], 4), [1, 2])
        self.assertEqual(dataset.spread([], 3), [])

    def test_collect_finished_days_only_and_idempotent(self):
        import unittest.mock as m
        from datetime import date
        with m.patch.object(dataset, "is_dark", return_value=False):
            added = dataset.collect(self.s, today=date(2026, 12, 15))
            self.assertEqual(sorted(p.name for p in added),
                             ["cam1_timelapse_2026-12-13T06-00-01.jpg", "cam1_timelapse_2026-12-13T17-00-01.jpg",
                              "cam1_timelapse_2026-12-14T06-00-01.jpg", "cam1_timelapse_2026-12-14T17-00-01.jpg"])
            self.assertEqual(dataset.collect(self.s, today=date(2026, 12, 15)), [])

    def test_neighbours(self):
        nb = neighbours("cam1_timelapse_2026-12-13T10-00-01", self.root / "archive", 90, 2)
        self.assertEqual(sorted(p.name[-12:-7] for p in nb), ["09-00", "11-00"])
        self.assertEqual(neighbours("cam1_timelapse_2026-12-15T08-00-01", self.root / "archive", 90, 2), [])

    def make_export(self, names, folder="export", classes="['leaf', 'fruit']"):
        exp = self.root / folder
        for split, name in names:
            (exp / split / "images").mkdir(parents=True, exist_ok=True)
            (exp / split / "images" / f"{name}_jpg.rf.abc123.jpg").write_bytes(b"rf")
            write_labels(exp / split / "labels" / f"{name}_jpg.rf.abc123.txt", [Det(0, SQUARE), Det(1, SQUARE)])
        (exp / "data.yaml").write_text(f"nc: 2\nnames: {classes}\n")
        return exp

    def test_import_remaps_classes_and_uses_archive_photo(self):
        exp = self.make_export([("train", "cam1_timelapse_2026-12-13T10-00-01")])
        self.assertEqual(dataset.import_export(self.s, exp), 1)
        stem = "cam1_timelapse_2026-12-13T10-00-01"
        self.assertEqual((self.s.images / f"{stem}.jpg").read_bytes(), b"x")          # archive copy, not "rf"
        self.assertEqual([d.cls for d in read_labels(self.s.human_labels / f"{stem}.txt")], [1, 0])
        self.assertIn("imported", (self.s.human_labels / "index.csv").read_text())

    def test_block_style_names_and_bad_classes(self):
        exp = self.make_export([("train", "cam1_timelapse_2026-12-13T11-00-01")], "e2")
        (exp / "data.yaml").write_text("nc: 2\nnames:\n  0: fruit\n  1: leaf\n")
        self.assertEqual(dataset.import_export(self.s, exp), 1)
        bad = self.make_export([("train", "cam1_timelapse_2026-12-13T12-00-01")], "e3", "['leaf', 'stem']")
        with self.assertRaises(SystemExit):
            dataset.import_export(self.s, bad)

    def test_test_set_never_trained_on(self):
        stem = "cam1_timelapse_2026-12-13T10-00-01"
        dataset.import_export(self.s, self.make_export([("train", stem)]))                  # first as training
        dataset.import_export(self.s, self.make_export([("test", stem)], "t"), as_test=True)  # then as test
        self.assertFalse((self.s.images / f"{stem}.jpg").exists())
        self.assertFalse((self.s.human_labels / f"{stem}.txt").exists())
        self.assertIn(stem, dataset.test_stems(self.s))
        (self.s.images / f"{stem}.jpg").write_bytes(b"x")          # even if it sneaks back in
        write_labels(self.s.auto_labels / f"{stem}.txt", [Det(1, SQUARE)])
        train, val = training.training_items(self.s, seed=1)
        self.assertNotIn(stem, {i.stem for i, _ in train + val})
        dataset.import_export(self.s, self.make_export([("train", stem)], "again"))   # re-import as training
        self.assertFalse((self.s.human_labels / f"{stem}.txt").exists())

    def test_training_items_prefer_human(self):
        for h in range(6, 14):
            stem = f"cam1_timelapse_2026-12-13T{h:02d}-00-01"
            (self.s.images).mkdir(parents=True, exist_ok=True)
            (self.s.images / f"{stem}.jpg").write_bytes(b"x")
            write_labels(self.s.auto_labels / f"{stem}.txt", [Det(1, SQUARE)])
            if h < 10:
                write_labels(self.s.human_labels / f"{stem}.txt", [Det(1, SQUARE)])
        train, val = training.training_items(self.s, seed=1)
        self.assertEqual(len(train) + len(val), 8)
        self.assertTrue(all("human" in str(l) for _, l in val))                 # val from human labels
        human_used = [l for i, l in train + val if i.stem.endswith(("T06-00-01", "T09-00-01"))]
        self.assertTrue(all("human" in str(l) for l in human_used))


class ConfigTests(unittest.TestCase):
    def test_repo_config_loads(self):
        s = load_settings()
        self.assertEqual(s.classes, ["fruit", "leaf"])
        self.assertTrue(s["student"]["base"].endswith(".pt"))
        self.assertTrue(s["teacher"]["initial"].endswith(".pt"))


class CountTests(unittest.TestCase):
    def test_parse_photo(self):
        from greenery_vision.count import parse_photo
        m = parse_photo(Path("cam1_timelapse_2026-12-14T07-00-01.jpg"))
        self.assertEqual((m["camera"], m["kind"], m["taken"].hour), ("cam1", "timelapse", 7))
        self.assertEqual(parse_photo(Path("cam1_before_watering_2026-12-14T07-00-01.jpg"))["kind"], "before_watering")
        self.assertIsNone(parse_photo(Path("weird.jpg")))
        self.assertIsNone(parse_photo(Path("cam1_x_notatime.jpg")))

    def test_counts_round_trip_sorted_by_time(self):
        from greenery_vision.count import read_counts, write_counts
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results" / "counts.csv"
            rows = {"b": {"photo": "b", "taken": "2026-12-15T07:00:00", "leaves": 90, "model": "m"},
                    "a": {"photo": "a", "taken": "2026-12-14T07:00:00", "leaves": "", "model": "m"}}
            write_counts(path, rows)
            back = read_counts(path)
            self.assertEqual(list(back), ["a", "b"])
            self.assertEqual((back["a"]["leaves"], back["b"]["leaves"]), ("", "90"))
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_lock_skips_when_busy(self):
        import subprocess
        from greenery_vision.count import vision_lock
        src = Path(__file__).resolve().parent.parent / "src"
        with tempfile.TemporaryDirectory() as tmp:
            s = settings(Path(tmp))
            code = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path;"
                    "from greenery_vision.config import load_settings; from greenery_vision.count import vision_lock;"
                    "s = load_settings(Path(sys.argv[2]) / 'config.toml', Path(sys.argv[2]));"
                    "print(vision_lock(s, wait=False).__enter__())")
            other = [sys.executable, "-c", code, str(src), tmp]
            with vision_lock(s, wait=False) as got:
                self.assertTrue(got)
                busy = subprocess.run(other, capture_output=True, text=True).stdout.strip()
            free = subprocess.run(other, capture_output=True, text=True).stdout.strip()
            self.assertEqual((busy, free), ("False", "True"))


try:
    import cv2  # noqa: F401
    import numpy as np
except ImportError:          # the system python on a laptop; the server's venv has both
    np = None


class _FakeResult:
    """What ultralytics returns, reduced to what count.measure reads."""
    def __init__(self, classes):
        square = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], dtype=np.float32)
        self.orig_shape = (1000, 1000)
        self.boxes = type("B", (), {"cls": _Tensor(classes)})()
        self.masks = type("M", (), {"xy": [square + 10 * i for i in range(len(classes))]})()


class _Tensor(list):
    def int(self):
        return self

    def tolist(self):
        return list(self)


class _FakeModel:
    def __init__(self, per_image):
        self.per_image = per_image

    def predict(self, path, **kw):
        return [_FakeResult(self.per_image[Path(path).stem])]


@unittest.skipIf(np is None, "needs numpy + opencv (in the venv)")
class CalibrationTests(unittest.TestCase):
    def test_factor_and_spread(self):
        from greenery_vision.count import calibrate, measure
        with tempfile.TemporaryDirectory() as tmp:
            s = settings(Path(tmp))
            (s.test_dir / "images").mkdir(parents=True)
            real = {"a": [1] * 12 + [0], "b": [1] * 9}         # hand labels: leaves (1) and fruit (0)
            counted = {"a": [1] * 8 + [0], "b": [1] * 6}         # the model finds fewer
            for stem, classes in real.items():
                (s.test_dir / "images" / f"{stem}.jpg").write_bytes(b"x")
                write_labels(s.test_dir / "labels" / f"{stem}.txt", [Det(c, SQUARE) for c in classes])
            r = calibrate(s, _FakeModel(counted), "m-1", 0.5, 640)
            self.assertEqual((r["leaves"]["counted"], r["leaves"]["real"]), (14, 21))
            self.assertEqual((r["leaves"]["factor"], r["leaves"]["low"], r["leaves"]["high"]), (1.5, 1.5, 1.5))
            self.assertFalse(r["fruit"]["reliable"])
            self.assertTrue((Path(tmp) / "results" / "calibration.json").exists())
            numbers, dets = measure(_FakeModel(counted), s.test_dir / "images" / "a.jpg", 0.5, 640, s.classes)
            self.assertEqual((numbers["leaves"], numbers["fruit"], len(dets)), (8, 1, 9))
            self.assertGreater(float(numbers["leaf_area_pct"]), 4)          # 8 overlapping squares


if __name__ == "__main__":
    unittest.main()
