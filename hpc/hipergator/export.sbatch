#!/bin/bash
#SBATCH --job-name=artery-export
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
# After training: models -> $WORK/models/final_<loss>_loss.pt (split for GitHub); both models scored side
# by side on the held-out cases, with an STL per model per case, in $WORK/export. Submitted by run_all.sh.
set -euo pipefail
source "$REPO/hpc/hipergator/config.sh"
activate_env
mkdir -p "$WORK/models"
CMP="$WORK/cmp_models"
rm -rf "$CMP"
mkdir -p "$CMP"
for LOSS in $LOSSES; do
  run="$WORK/runs/dynunet_$LOSS"
  if [[ -f "$run/final.pt" ]]; then
    rm -f "$WORK/models/final_${LOSS}_loss.pt".part*
    cp "$run/final.pt" "$WORK/models/final_${LOSS}_loss.pt"
    ln -s "$WORK/models/final_${LOSS}_loss.pt" "$CMP/"
  else
    echo "skipping $LOSS: no final.pt (cancelled or unfinished)"
  fi
done
ls "$CMP"/*.pt >/dev/null 2>&1 || { echo "no finished models to export"; exit 1; }
python "$REPO/scripts/evaluate.py" --records "$WORK/cache/records.json" --models "$CMP" \
  --cases "$VAL_CASES" --out "$WORK/export" --compare
python -c "
import sys
from pathlib import Path
from arteryseg.models import split_checkpoint
for p in sorted(Path('$WORK/models').glob('final_*_loss.pt')):
    print('split', [q.name for q in split_checkpoint(p)])
"
echo "Models: $WORK/models   Comparison: $WORK/export/comparison.md   STLs + metrics.json: $WORK/export"
