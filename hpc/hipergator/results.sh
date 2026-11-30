#!/bin/bash
# After training: print the comparison table and draw the training curves.
#   bash hpc/hipergator/results.sh
# Writes $WORK/export/curves.png and curves.csv (open the PNG in Open OnDemand's file browser).
set -euo pipefail
source "$(dirname "$0")/config.sh"
activate_env
python -c "import matplotlib" 2>/dev/null || pip install -q matplotlib
RUNS=()
for LOSS in $LOSSES; do [[ -f "$WORK/runs/dynunet_$LOSS/log.jsonl" ]] && RUNS+=("$WORK/runs/dynunet_$LOSS"); done
[[ ${#RUNS[@]} -gt 0 ]] || { echo "no runs with a log.jsonl under $WORK/runs"; exit 1; }
python "$REPO/scripts/plot_curves.py" "${RUNS[@]}" --out "$WORK/export/curves.png"
echo
if [[ -f "$WORK/export/comparison.md" ]]; then
  cat "$WORK/export/comparison.md"
else
  echo "No comparison yet ($WORK/export/comparison.md): the export job has not finished."
fi
echo
echo "Files: $WORK/export  (comparison.md, metrics.json, curves.png, one STL per model per held-out case)"
echo "Models: $WORK/models"
