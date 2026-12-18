"""One training round, and the small commands around it.

    python3 src/vision.py round                 collect → auto-label → train → score → promote → pack
    python3 src/vision.py count [--recount]     count leaves/fruit on every archived photo (results/counts.csv)
    python3 src/vision.py collect               just copy new photos from the archive
    python3 src/vision.py import EXPORT_DIR     Roboflow YOLO export → human labels
    python3 src/vision.py import EXPORT_DIR --test    → the fixed test set (never trained on)
    python3 src/vision.py status                dataset counts, teacher, last rounds
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from greenery_vision import dataset
from greenery_vision.config import Settings, load_settings

log = logging.getLogger("loop")


def next_round_dir(s: Settings) -> Path:
    s.rounds.mkdir(parents=True, exist_ok=True)
    done = [int(p.name) for p in s.rounds.iterdir() if p.is_dir() and p.name.isdigit()]
    return s.rounds / f"{(max(done) + 1) if done else 1:03d}"


def ensure_teacher(s: Settings) -> None:
    if s.teacher.exists():
        return
    initial = s.path(s["teacher"]["initial"])
    if not initial.exists():
        raise SystemExit(f"no teacher: put the first teacher model at {initial}")
    s.models.mkdir(parents=True, exist_ok=True)
    shutil.copy2(initial, s.teacher)
    (s.models / "teacher.json").write_text(json.dumps({"source": str(initial.name), "round": None}, indent=1))


def run_round(s: Settings) -> dict:
    from greenery_vision import teacher as T
    from greenery_vision import training as TR

    ensure_teacher(s)
    for p in ("base",):
        if not s.path(s["student"][p]).exists():
            raise SystemExit(f"no student base model at {s.path(s['student'][p])}")
    rd = next_round_dir(s)
    rd.mkdir()
    report: dict = {"round": rd.name, "started": datetime.now().isoformat(timespec="seconds")}
    t0 = time.time()

    report["collected"] = len(dataset.collect(s))

    predict = T.Predictor(s.teacher, int(s["teacher"].get("imgsz", 640)))
    auto = T.auto_label(s, predict, rd.name)
    report["auto_labels"] = {k: auto[k] for k in ("photos", "kept", "dropped")}
    report["dataset"] = dataset.status(s)
    report["minutes_labelling"] = round((time.time() - t0) / 60, 1)

    t1 = time.time()
    data_yaml = TR.build_round_data(s, rd, seed=int(rd.name))
    best = TR.train_student(s, data_yaml, rd)
    report["minutes_training"] = round((time.time() - t1) / 60, 1)

    th = TR.test_hash(s)
    info = TR.teacher_info(s)
    if th is None:
        report["promoted"] = False
        report["note"] = "no test set yet: student kept in this round, teacher unchanged"
    else:
        if info.get("test_hash") != th or "score" not in info:      # test set changed: re-score teacher
            info["score"] = TR.score(s, s.teacher, rd, "eval_teacher")
            info["test_hash"] = th
        student_score = TR.score(s, best, rd, "eval_student")
        report["teacher_score"], report["student_score"] = info["score"], student_score
        margin = float(s["promote"].get("margin", 0.005))
        metric = s["promote"].get("metric", "seg_map50")
        report["metric"] = metric
        promoted = student_score[metric] > info["score"][metric] + margin
        report["promoted"] = promoted
        if promoted:
            shutil.copy2(s.teacher, s.models / "teacher_prev.pt")
            shutil.copy2(best, s.teacher)
            info = {"source": f"round {rd.name}", "round": rd.name, "score": student_score, "test_hash": th,
                    "promoted": datetime.now().isoformat(timespec="seconds")}
            export_onnx(s)
        (s.models / "teacher.json").write_text(json.dumps(info, indent=1))

    student = T.Predictor(best, int(s["student"].get("imgsz", 640))) if best.exists() else None
    report["to_correct"] = T.pack_for_correction(s, predict, auto["rows"], student, rd / "to_correct")
    report["minutes_total"] = round((time.time() - t0) / 60, 1)
    (rd / "report.json").write_text(json.dumps(report, indent=1))
    append_history(s, report)
    cleanup(s)
    log.info("round %s done in %.0f min: promoted=%s", rd.name, report["minutes_total"], report["promoted"])
    return report


def export_onnx(s: Settings) -> None:
    try:
        from ultralytics import YOLO
        out = YOLO(str(s.teacher)).export(format="onnx", imgsz=int(s["teacher"].get("imgsz", 640)))
        shutil.move(out, s.models / "teacher.onnx")
    except Exception:
        log.exception("ONNX export failed (the .pt teacher is still updated)")


def append_history(s: Settings, r: dict) -> None:
    row = {"round": r["round"], "started": r["started"], "photos": r["dataset"]["images"],
           "human": r["dataset"]["human"], "auto": r["dataset"]["auto"], "test": r["dataset"]["test"],
           "teacher_map50": r.get("teacher_score", {}).get("seg_map50", ""),
           "student_map50": r.get("student_score", {}).get("seg_map50", ""),
           "teacher_map50_95": r.get("teacher_score", {}).get("seg_map50_95", ""),
           "student_map50_95": r.get("student_score", {}).get("seg_map50_95", ""),
           "promoted": r["promoted"], "minutes": r["minutes_total"]}
    path = s.rounds / "history.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def cleanup(s: Settings) -> None:
    keep = int(s["keep"].get("rounds_with_weights", 3))
    rounds = sorted(p for p in s.rounds.iterdir() if p.is_dir() and p.name.isdigit())
    for old in rounds[:-keep] if keep else rounds:
        for sub in ("train/weights", "data", "eval_teacher", "eval_student"):
            shutil.rmtree(old / sub, ignore_errors=True)


def print_status(s: Settings) -> None:
    print("dataset:", dataset.status(s))
    from greenery_vision.training import teacher_info
    print("teacher:", teacher_info(s) or "(none yet: first round copies the initial teacher)")
    hist = s.rounds / "history.csv"
    if hist.exists():
        print("last rounds:")
        for line in hist.read_text().splitlines()[-6:]:
            print("  " + line)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Chuck's Greenery vision: dataset + training loop.")
    p.add_argument("--config", type=Path)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("round"); sub.add_parser("collect"); sub.add_parser("status")
    cnt = sub.add_parser("count", help="count leaves/fruit with the current teacher")
    cnt.add_argument("--recount", action="store_true", help="count every photo again")
    imp = sub.add_parser("import"); imp.add_argument("export", type=Path)
    imp.add_argument("--test", action="store_true", help="import as the fixed test set")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("ultralytics",):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    s = load_settings(args.config)
    from greenery_vision.count import count, vision_lock
    if args.cmd == "round":
        with vision_lock(s, wait=True):          # waits for a count that is still running
            print(json.dumps(run_round(s), indent=1))
    elif args.cmd == "count":
        with vision_lock(s, wait=False) as got:
            if not got:
                log.info("a round or count is running: skipping this count")
                return 0
            print(json.dumps(count(s, recount=args.recount)))
    elif args.cmd == "collect":
        dataset.collect(s)
    elif args.cmd == "import":
        dataset.import_export(s, args.export, as_test=args.test)
    elif args.cmd == "status":
        print_status(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
