# Edit these for your HiPerGator account, then: source hpc/hipergator/config.sh
# (every script in this folder sources it automatically)

export GROUP="${GROUP:-gaitor_club}"                    # your HiPerGator group, see: id -gn  or  showAssoc $USER
export QOS="${QOS:-$GROUP}"                               # "$GROUP-b" for burst QOS
export WORK="${WORK:-/blue/$GROUP/$USER/arteryseg}"       # data, cache, runs, conda env live here (not /home)
export REPO="${REPO:-$WORK/BrainBrainTrainTrain}"
export ENV_PREFIX="${ENV_PREFIX:-$WORK/env}"

# GPU: check what your group can use with `sinfo -s` and the UFRC docs.
#   A100 80GB:  GPU_PARTITION=gpu       GPU_GRES=a100:1
#   B200:       GPU_PARTITION=hpg-b200  GPU_GRES=1   (much faster in fp32, if your group has access)
export GPU_PARTITION="${GPU_PARTITION:-hpg-b200}"
export GPU_GRES="${GPU_GRES:-b200:1}"
export CPU_PARTITION="${CPU_PARTITION:-hpg-default}"

# Training: DynUNet, same recipe as the released model (fp32, 160^3 patches, batch 2, augmentation).
# One GPU job per loss, run in parallel, same seed, so both see identical data and differ only in the loss:
#   og     = batch soft Dice + BCE (what the released model used)  -> models/final_og_loss.pt
#   harsha = 0.5 CE + 0.25 Dice + 0.25 clDice + 0.5 Skeleton Recall  -> models/final_harsha_loss.pt
export LOSSES="${LOSSES:-og harsha}"
export SEED="${SEED:-2026}"
export TRAIN_STEPS="${TRAIN_STEPS:-14000}"      # same number of steps for every loss (the released model: ~14k)
export SEC_PER_STEP="${SEC_PER_STEP:-1.3}"      # only for the job time limit; jobs requeue and resume past it
# Held out of training for both models and used to compare them (case ids from cases.json).
export VAL_CASES="${VAL_CASES:-pat035,093,161,case012,pat097,026}"
export PATCH="${PATCH:-160}"
export BATCH="${BATCH:-2}"

# Load conda and activate the env (safe under `set -euo pipefail`).
activate_env() {
  set +u
  module load conda
  eval "$(conda shell.bash hook)"
  conda activate "$ENV_PREFIX"
  set -u
}
