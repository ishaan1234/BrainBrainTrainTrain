#!/bin/bash
#SBATCH --job-name=artery-predict
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
# Segment one scan on a GPU. MODEL defaults to the og-loss model; pass final_harsha_loss.pt for the other.
#   sbatch --partition=$GPU_PARTITION --gres=gpu:$GPU_GRES --account=$GROUP --qos=$QOS \
#          hpc/hipergator/predict.sbatch /path/to/dicom_folder /path/to/output [model.pt]
set -euo pipefail
source "$REPO/hpc/hipergator/config.sh"
activate_env
MODEL="${3:-$WORK/models/final_og_loss.pt}"
[[ -e "$MODEL" || -e "$MODEL.part00" ]] || MODEL="$REPO/models"
python "$REPO/scripts/predict.py" "${1:?input DICOM folder / zip / NIfTI}" --models "$MODEL" --out "${2:?output folder}"
