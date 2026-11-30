#!/bin/bash
# Commit the trained models and the comparison to the GitHub repo and push.
#   bash hpc/hipergator/publish_github.sh                  # both models as candidates + results
#   bash hpc/hipergator/publish_github.sh --promote og      # ...and make that one the default model
#
# Pushed: models/candidates/final_<loss>_loss.pt.part*, comparisons/<date>/comparison.md, curves.png, curves.csv.
# Never pushed: scans, labels, STLs or per-case metrics (the repo is public).
# The push asks for your GitHub username and, as the password, a personal access token with write
# access to this repo (github.com -> Settings -> Developer settings -> Personal access tokens).
# Needs your git identity set (git config --global user.name / user.email); it never invents one.
set -euo pipefail
source "$(dirname "$0")/config.sh"
PROMOTE=""
[[ "${1:-}" == --promote ]] && PROMOTE="${2:?--promote needs a loss name, e.g. og or harsha}"
cd "$REPO"
if ! git config user.email >/dev/null; then
  # Never guess: a made-up <name>@users.noreply.github.com links the commit to whichever GitHub account
  # happens to have that name. Use your own address from github.com/settings/emails.
  echo "No git identity on this machine. Set yours once, then re-run:"
  echo "  git config --global user.name \"Your Name\""
  echo "  git config --global user.email \"<id>+<github-username>@users.noreply.github.com\""
  exit 1
fi
[[ "$(git branch --show-current)" == main ]] || {
  echo "Run this on the main branch (you are on '$(git branch --show-current)'): git checkout main && git pull"; exit 1; }
echo "Committing as: $(git config user.name) <$(git config user.email)>   (wrong? git config --global user.name/user.email, and"
echo "  check no repo-level override: git config --local --get user.email)"
git pull --ff-only

mkdir -p models/candidates
n=0
for LOSS in $LOSSES; do
  parts=("$WORK/models/final_${LOSS}_loss.pt".part*)
  [[ -e "${parts[0]}" ]] || { echo "no $WORK/models/final_${LOSS}_loss.pt parts yet: skipping $LOSS"; continue; }
  rm -f "models/candidates/final_${LOSS}_loss.pt".part*
  cp "${parts[@]}" models/candidates/
  n=$((n + 1))
done
[[ $n -gt 0 ]] || { echo "nothing to publish: has the export job finished?"; exit 1; }

DEST="comparisons/$(date +%Y-%m-%d)"
mkdir -p "$DEST"
if [[ -f "$WORK/export/comparison.md" ]]; then
  # keep the table, drop the line naming the held-out cases
  { echo "Held-out comparison ($(echo "$VAL_CASES" | tr ',' '\n' | wc -l) cases), $TRAIN_STEPS steps per model, seed $SEED"
    tail -n +2 "$WORK/export/comparison.md"; } > "$DEST/comparison.md"
fi
for f in curves.png curves.csv; do [[ -f "$WORK/export/$f" ]] && cp "$WORK/export/$f" "$DEST/"; done

git add models "$DEST"
if ! git diff --cached --quiet; then
  git commit -q -m "Models and comparison from $(date +%Y-%m-%d) (${LOSSES// /, })"
fi
if [[ -n "$(git log --oneline '@{u}..' 2>/dev/null)" ]]; then   # also retries a push that failed last time
  git push
  echo "pushed: $(git log --oneline -1)"
else
  echo "nothing new to push"
fi
[[ -n "$PROMOTE" ]] && bash scripts/promote_model.sh "$PROMOTE"
exit 0
