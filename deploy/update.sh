#!/usr/bin/env bash
# Pull new commits for chucks-greenery-vision and apply them, safely:
#   - never while a training round or a count is running (skips; the next hour tries again)
#   - never over local edits (skips and says so)
#   - only fast-forwards (never merges or rewrites anything)
#   - rolls back if the tests fail, so the old version keeps running
#
# Run hourly by chucks-greenery-vision-update.timer (a user unit, no sudo). By hand:
#   bash deploy/update.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
say() { echo "[update.sh] $*"; }
die() { say "ERROR: $*"; exit 1; }

exec 9>"$REPO/.vision.lock"          # the same lock the round and the count take
flock -n 9 || { say "a round or count is running: trying again next hour"; exit 0; }

changed="$(git status --porcelain --untracked-files=no)"
if [[ -n $changed ]]; then
    echo "$changed"
    die "local changes, not updating. Inspect with 'git -C $REPO diff'"
fi

git fetch --quiet origin || die "git fetch failed (network or SSH key?)"
old="$(git rev-parse HEAD)"
new="$(git rev-parse '@{upstream}')"
if [[ $old == "$new" ]]; then
    say "up to date at $(git rev-parse --short HEAD)"
    exit 0
fi

git merge --ff-only --quiet '@{upstream}' || die "can't fast-forward: local commits that aren't on GitHub"
say "updated $(git rev-parse --short "$old") -> $(git rev-parse --short "$new"):"
git log --oneline "$old..$new"

if ! venv/bin/python -m unittest discover -s tests -q; then
    git reset --hard --quiet "$old"   # safe: the tree was clean before the merge
    die "new version failed its tests; rolled back to $(git rev-parse --short "$old")"
fi

if ! git diff --quiet "$old" "$new" -- requirements.txt; then
    say "requirements.txt changed, installing packages"
    venv/bin/pip install --quiet -r requirements.txt || die "pip install failed (the code is updated)"
fi

# Runs the *new* setup.sh in a fresh process, so changes to the deploy files themselves apply.
if ! git diff --quiet "$old" "$new" -- deploy/; then
    say "deploy/ changed, reinstalling systemd units"
    bash "$REPO/deploy/setup.sh" --units-only
fi

say "update applied"
