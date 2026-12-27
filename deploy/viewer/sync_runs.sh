#!/usr/bin/env bash
# Upload this user's evaluation outputs to the shared bucket. Run it ON A CLUSTER LOGIN NODE:
# compute nodes have no internet (see src/pipeline/api_proxy.py), the login nodes do.
# Running stages upload themselves (src/pipeline/upload.py); this is for catching up.
#
#   KEY_FILE=/fast/$USER/gcloud-config/sb-upload-key.json deploy/viewer/sync_runs.sh
#   KEY_FILE=... deploy/viewer/sync_runs.sh --every 600     # keep syncing (inside tmux)
#   DRY=1 KEY_FILE=... deploy/viewer/sync_runs.sh           # only show what would be uploaded
#
# KEY_FILE is the upload service account's key from deploy/viewer/grant_access.sh: it may read the
# bucket and write only under runs/<cluster user>/. Uses rclone, a single binary, not gcloud:
#   - gcloud loads a bundled Python and thousands of files; from Lustre (/fast) its start-up alone
#     took more than ten minutes, and its SQLite files fail there with "disk I/O error";
#   - login nodes allow 100 tasks (threads included) per user; gcloud's default worker pool went
#     past that and locked the user out of new ssh sessions on that node.
# rclone is held to a few threads below (GOMAXPROCS, --transfers, --checkers).
#
# Mirrors scripts/view_snapshot.sh: checkpoints (*.pt), agent workspace data and __pycache__
# stay behind. Only new or changed files are uploaded; nothing in the bucket is ever deleted.
# EXCLUDE_FILE lists run names (one per line, # comments) that are never uploaded; taking a run
# out of the bucket also needs `gcloud storage rm -r gs://$BUCKET/runs/$USER/<run>/`.
set -euo pipefail
BUCKET="${BUCKET:-scalingbench-runs-6kyk6}"
RUN_USER="${RUN_USER:-$USER}"
# the mpi backend's output_folder (src/cluster/backends.yaml)
SRC_DIRS="${SRC_DIRS:-/fast/$USER/scalingbench/evaluation_output}"
EXCLUDE_FILE="${EXCLUDE_FILE:-$(dirname "$0")/exclude_runs.txt}"
RCLONE="${RCLONE:-$(command -v rclone || echo /fast/$USER/bin/rclone)}"
: "${KEY_FILE:?set KEY_FILE to the upload service account key}"

export GOMAXPROCS="${GOMAXPROCS:-2}"
# the remote is defined in the environment; no rclone.conf is needed (the home quota is full)
export RCLONE_CONFIG=/dev/null
export RCLONE_CONFIG_SBGCS_TYPE="google cloud storage"
export RCLONE_CONFIG_SBGCS_SERVICE_ACCOUNT_FILE="$KEY_FILE"
export RCLONE_CONFIG_SBGCS_BUCKET_POLICY_ONLY=true

run_filters() {
  [ -f "$EXCLUDE_FILE" ] || return 0
  grep -vE '^\s*(#|$)' "$EXCLUDE_FILE" | while read -r run; do echo "--exclude=/$run/**"; done
}

sync_once() {
  local filters
  mapfile -t filters < <(run_filters)
  for d in $SRC_DIRS; do
    [ -d "$d" ] || continue
    echo "$(date -u +%H:%M:%SZ) $d -> gs://$BUCKET/runs/$RUN_USER/"
    if ! "$RCLONE" copy "$d" "sbgcs:$BUCKET/runs/$RUN_USER" \
      "${filters[@]}" --exclude '*.pt' --exclude 'workspace/data/**' --exclude '__pycache__/**' \
      --transfers 4 --checkers 4 --stats-one-line --stats 0 ${DRY:+--dry-run}; then
      echo "warning: sync of $d failed (will retry next round)" >&2
    fi
  done
}

if [ "${1:-}" = "--every" ]; then
  while true; do sync_once; sleep "${2:?seconds}"; done
else
  sync_once
fi
