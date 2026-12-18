# Chuck's Greenery: vision

Leaf and fruit segmentation for [chucks-greenery](https://github.com/MagnusDaroe/chucks-greenery):
a dataset that grows from the camera's daily photos, and a slow self-training loop
(teacher → automatic labels → student → keep it only if it scores better) that runs on
the server's CPU.

Classes: `0 = fruit`, `1 = leaf` (Ultralytics YOLO26 segmentation).

## Layout

```
config.toml           all settings: archive path, teacher/student models, filter, training
src/vision.py         round | collect | import EXPORT [--test] | status
src/greenery_vision/  dataset (collect, Roboflow import), teacher (auto-labels + timelapse check),
                      training (round data, student, test scores), loop (one round)
src/pre_annotate.py   label photos with a model, as a Roboflow upload (images/ labels/ data.yaml)
deploy/               setup.sh, update.sh + user systemd units (round 19:00, count :20, git update :40; 4.5 GB memory cap)
tests/                python3 -m unittest discover tests   (no model needed)
dataset/              (not in git) images, human + automatic labels, fixed test set, manifest
models/               (not in git) base models, current best (teacher)
rounds/NNN/           (not in git) one folder per training round: model, scores, log
```

## Principles

- **Fixed test set**: a few fully hand-annotated photos, never trained on. A new model
  only becomes the teacher if it scores better on them.
- **Every label records its origin**: human-verified, or automatic (model round, confidence).
- **Students start from the human-label model**, not from the previous automatic-label
  model, so errors don't pile up round after round.
- **The human corrects a few photos per round**, chosen where the model is least sure.

## One round

1. **collect**: copy new photos from the archive (finished days only, ≤ 4 a day, no black ones)
2. **auto-label**: the teacher labels every photo without human labels; a detection is only kept
   if a neighbouring frame (±90 min) has the same leaf/fruit there
3. **train**: a student starting from `student.base`, on human + automatic labels (+ replay)
4. **score**: teacher and student on the fixed test set; the student becomes the teacher only
   if it beats it (no test set yet → nothing is promoted)
5. **pack**: the 5 photos the teacher is least sure about, pre-annotated, in
   `rounds/NNN/to_correct/` — upload that folder to Roboflow, correct, export (YOLO), then
   `python3 src/vision.py import <export>`

## Setup (server)

```bash
bash deploy/setup.sh       # venv, packages, user systemd units, timers (round 19:00, count hourly, update hourly)
# models: put the first teacher and the student base where config.toml points (models/)
systemctl --user start --no-block chucks-greenery-vision     # a round right now
journalctl --user -u chucks-greenery-vision -f               # follow it
python3 src/vision.py status                                 # dataset, teacher, last rounds
```

The test set: annotate 5-8 photos completely in Roboflow, export (YOLO segmentation), then
`python3 src/vision.py import <export> --test`. Those photos are then never trained on.

## Updates

The server is a git clone. Every hour (at :40) `deploy/update.sh` fetches from GitHub and
fast-forwards, but never during a round or a count, never over local edits, and it rolls
back if the tests fail. Changes in `deploy/` reinstall the systemd units. So: push, and the
server runs it within the hour. By hand: `systemctl --user start chucks-greenery-vision-update`,
log: `journalctl --user -u chucks-greenery-vision-update`.
