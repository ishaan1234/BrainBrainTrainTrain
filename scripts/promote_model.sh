#!/bin/bash
# Make one of the candidate models the default (models/dynunet.pt), commit it, and push.
#   bash scripts/promote_model.sh og        # or: harsha
# Run from the repo root of any clone. Uses your own git identity and GitHub login.
set -euo pipefail
NAME="${1:?usage: promote_model.sh <candidate name, e.g. og or harsha>}"
cd "$(dirname "$0")/.."
shopt -s nullglob
src=(models/candidates/final_${NAME}_loss.pt.part*)
[[ ${#src[@]} -gt 0 ]] || { echo "no models/candidates/final_${NAME}_loss.pt.part* in this clone"; exit 1; }
git config user.email >/dev/null || { echo "Set your git identity first: git config --global user.name ... / user.email ..."; exit 1; }
[[ "$(git branch --show-current)" == main ]] || {
  echo "Run this on the main branch (you are on '$(git branch --show-current)'): git checkout main && git pull"; exit 1; }
echo "Committing as: $(git config user.name) <$(git config user.email)>   (wrong? git config --global user.name/user.email, and"
echo "  check no repo-level override: git config --local --get user.email)"
git pull --ff-only
git rm -q --ignore-unmatch models/*.pt.part*
for p in "${src[@]}"; do cp "$p" "models/dynunet.pt.${p##*.pt.}"; done
git add models
git commit -q -m "Default model: ${NAME} loss"
git push
echo "default model is now the ${NAME}-loss model: $(git log --oneline -1)"
