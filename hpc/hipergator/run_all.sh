#!/bin/bash
# Submit the whole chain: preprocess -> train (one GPU job per loss, in parallel) -> export + comparison.
#   bash hpc/hipergator/run_all.sh            # everything
#   bash hpc/hipergator/run_all.sh --skip-prep # cache already built
set -euo pipefail
source "$(dirname "$0")/config.sh"
[[ "$GROUP" == CHANGE_ME ]] && { echo "Set GROUP in hpc/hipergator/config.sh first"; exit 1; }
[[ -f "$WORK/cases.json" ]] || { echo "No $WORK/cases.json: run get_data.sh first"; exit 1; }
cd "$WORK"
export REPO
ACC=(--account="$GROUP" --qos="$QOS")
read -ra LOSS_LIST <<< "$LOSSES"
LAST=$(( ${#LOSS_LIST[@]} - 1 ))

DEP=()
if [[ "${1:-}" != --skip-prep ]]; then
  PREP=$(sbatch --parsable "${ACC[@]}" --partition="$CPU_PARTITION" --export=ALL "$REPO/hpc/hipergator/prep.sbatch")
  echo "prep   job $PREP"
  DEP=(--dependency=afterok:$PREP)
fi
# job time limit = estimated training time + 45 min for startup, evaluations and the final save, at most 20 h
# (longer runs continue automatically: the job requeues itself and resumes)
EST=$(python3 -c "print(int($TRAIN_STEPS * $SEC_PER_STEP / 60) + 45)")
LIMIT=$(( EST < 1200 ? EST : 1200 ))
TRAIN=$(sbatch --parsable "${ACC[@]}" "${DEP[@]}" --partition="$GPU_PARTITION" --gres="gpu:$GPU_GRES" \
  --time="$LIMIT" --array=0-$LAST --export=ALL "$REPO/hpc/hipergator/train.sbatch")
echo "train  job $TRAIN (array 0-$LAST, losses: $LOSSES, $TRAIN_STEPS steps each, seed $SEED, held out: $VAL_CASES)"
EXPORT=$(sbatch --parsable "${ACC[@]}" --dependency=afterok:$TRAIN --partition="$GPU_PARTITION" \
  --gres="gpu:$GPU_GRES" --export=ALL "$REPO/hpc/hipergator/export.sbatch")
echo "export job $EXPORT (after both finish: models + side-by-side comparison on the held-out cases)"
echo "Logs in $WORK. Watch with these two commands:"
echo "  squeue -u $USER"
for i in $(seq 0 $LAST); do echo "  tail -f $WORK/artery-train-${TRAIN}_$i.log    # ${LOSS_LIST[$i]}"; done
