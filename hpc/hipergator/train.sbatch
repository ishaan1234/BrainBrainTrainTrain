#!/bin/bash
#SBATCH --job-name=artery-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48gb
#SBATCH --time=20:00:00
#SBATCH --signal=USR1@600
#SBATCH --requeue
#SBATCH --output=%x-%A_%a.log
# One DynUNet per array task, one task per loss in $LOSSES, all with the same seed and step count.
# The $VAL_CASES are held out. Submitted by run_all.sh.
# Resumable: if a job is stopped (time limit, preemption) it requeues itself and continues from state.pt.
set -euo pipefail
source "$REPO/hpc/hipergator/config.sh"
activate_env
read -ra LOSS_LIST <<< "$LOSSES"
LOSS="${LOSS_LIST[$SLURM_ARRAY_TASK_ID]}"
nvidia-smi --query-gpu=name,memory.total --format=csv
rc=0
srun python -u "$REPO/scripts/train.py" --records "$WORK/cache/records.json" --arch dynunet --train all \
  --val "$VAL_CASES" --steps "$TRAIN_STEPS" --loss "$LOSS" --patch "$PATCH" --batch "$BATCH" --workers 10 \
  --seed "$SEED" --eval-every-min 60 --out "$WORK/runs/dynunet_$LOSS" || rc=$?
if [[ $rc -eq 99 ]]; then   # hit the time limit before finishing: state saved, go again
  echo "requeueing to resume"
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  exit 0
fi
exit $rc
