#!/usr/bin/env bash
# Set up chucks-greenery-vision on this machine, as the normal user (no sudo):
#   bash deploy/setup.sh               venv + packages + user systemd units + timers
#   bash deploy/setup.sh --no-timer    same, but don't enable the nightly training round
#   bash deploy/setup.sh --units-only  only reinstall the systemd units (used by update.sh)
# Timers: training round 19:00, leaf count hourly at :20, git update hourly at :40.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
say() { echo "[setup.sh] $*"; }
MODE="${1:-}"

install_units() {
    local units="$HOME/.config/systemd/user" f
    mkdir -p "$units"
    for f in deploy/chucks-greenery-vision*.service deploy/chucks-greenery-vision*.timer; do
        sed "s|@REPO@|$REPO|g" "$f" > "$units/$(basename "$f")"
    done
    systemctl --user daemon-reload
    # count + update always run; the round timer stays as it was unless this is a full setup
    systemctl --user enable --now chucks-greenery-vision-count.timer chucks-greenery-vision-update.timer >/dev/null
    say "units installed for $REPO"
}

if [ "$MODE" = "--units-only" ]; then
    install_units
    exit 0
fi

if [ ! -x venv/bin/python ]; then
    if python3 -m venv venv 2>/dev/null; then :; else
        say "python3-venv missing: creating venv without pip and bootstrapping pip"
        rm -rf venv; python3 -m venv --without-pip venv
        curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
        venv/bin/python /tmp/get-pip.py -q
    fi
fi
venv/bin/python -c "import torch" 2>/dev/null || \
    venv/bin/python -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
venv/bin/python -m pip install -q -r requirements.txt
say "python: $(venv/bin/python -c 'import torch, ultralytics; print("torch", torch.__version__, "ultralytics", ultralytics.__version__)')"

missing=0
for key in initial base; do
    path=$(venv/bin/python - "$key" <<'PY'
import sys, tomllib
c = tomllib.load(open("config.toml", "rb"))
print(c["teacher"]["initial"] if sys.argv[1] == "initial" else c["student"]["base"])
PY
)
    [ -f "$path" ] || { say "MISSING model: $path"; missing=1; }
done

venv/bin/python -m unittest discover tests >/dev/null 2>&1 && say "tests OK" || say "WARNING: tests failed"

loginctl enable-linger "$USER" 2>/dev/null && say "linger on: user services keep running after logout" \
    || say "WARNING: could not enable linger (run: sudo loginctl enable-linger $USER)"
install_units
if [ "$MODE" != "--no-timer" ]; then
    systemctl --user enable --now chucks-greenery-vision.timer >/dev/null
fi
systemctl --user list-timers 'chucks-greenery-vision*' --no-legend | awk '{print "[setup.sh] next: " $1, $2, $3, $NF}'
[ $missing = 0 ] || say "put the missing model file(s) in place before the first round"
say "start a round now:  systemctl --user start --no-block chucks-greenery-vision"
say "follow it:          journalctl --user -u chucks-greenery-vision -f"
