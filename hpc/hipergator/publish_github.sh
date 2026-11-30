#!/bin/bash
# Commit the trained models and the comparison to the GitHub repo and push.
#   bash hpc/hipergator/publish_github.sh                  # both models as candidates + results
#   bash hpc/hipergator/publish_github.sh --promote og      # ...and make that one the default model
#
# Pushed: models/candidates/final_<loss>_loss.pt.part*, comparisons/<date>/comparison.md, curves.png, curves.csv.
# Never pushed: scans, labels, STLs or per-case metrics (the repo is public).
# The push asks for your GitHub username and, as the password, a personal access token with write
# access to this repo (github.com -> Settings -> Developer settings -> Personal access tokens).
set -euo pipefail
source "$(dirname "$0")/config.sh"
PROMOTE=""
[[ "${1:-}" == --promote ]] && PROMOTE="${2:?--promote needs a loss name, e.g. og or harsha}"
cd "$REPO"
git pull --ff-only
git config user.name >/dev/null || git config user.name "$USER"
git config user.email >/dev/null || git config user.email "$USER@users.noreply.github.com"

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

if [[ -n "$PROMOTE" ]]; then
  src=(models/candidates/final_${PROMOTE}_loss.pt.part*)
  [[ -e "${src[0]}" ]] || { echo "no candidate for '$PROMOTE'"; exit 1; }
  git rm -q --ignore-unmatch models/*.pt.part*
  for p in "${src[@]}"; do cp "$p" "models/dynunet.pt.${p##*.pt.}"; done
  echo "default model is now the $PROMOTE-loss model"
fi

git add models "$DEST"
if git diff --cached --quiet; then echo "nothing changed"; exit 0; fi
git commit -q -m "Models and comparison from $(date +%Y-%m-%d) (${LOSSES// /, }${PROMOTE:+; default: $PROMOTE})"
git push
echo "pushed: $(git log --oneline -1)"
