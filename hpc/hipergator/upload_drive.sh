#!/bin/bash
# Copy results (comparison, curves, STLs, metrics) and the models to your Google Drive with rclone.
#   bash hpc/hipergator/upload_drive.sh [drive-folder-name]     # default folder: arteryseg_results
# Uploads to <folder>/<date>/export and <folder>/<date>/models. Re-running only sends what changed.
#
# One-time setup (needs a browser, so do it inside an Open OnDemand "HPG Desktop" session):
#   module load rclone && rclone config
#   n (new remote) -> name: gdrive -> storage: drive -> client_id/secret: blank -> scope: 1 (full access)
#   -> service account: blank -> advanced config: n -> auto config: y (a browser opens; sign in)
#   -> shared drive: n -> y (keep)
set -euo pipefail
source "$(dirname "$0")/config.sh"
FOLDER="${1:-arteryseg_results}"
REMOTE="${RCLONE_REMOTE:-gdrive}"
set +u; module load rclone; set -u
rclone listremotes | grep -qx "$REMOTE:" || {
  echo "No rclone remote '$REMOTE:' yet. Do the one-time setup at the top of this script first."; exit 1; }
DEST="$REMOTE:$FOLDER/$(date +%Y-%m-%d)"
[[ -d "$WORK/export" ]] && rclone copy "$WORK/export" "$DEST/export" --progress
[[ -d "$WORK/models" ]] && rclone copy "$WORK/models" "$DEST/models" --progress
echo "Uploaded to Google Drive: $FOLDER/$(date +%Y-%m-%d)"
