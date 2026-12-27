#!/usr/bin/env bash
# Snapshot the cluster's evaluation outputs to this machine and serve them with the trace viewer.
#
#   scripts/view_snapshot.sh            # sync, then serve on http://127.0.0.1:8000
#   PORT=8080 scripts/view_snapshot.sh
#   NO_SYNC=1 scripts/view_snapshot.sh  # serve the last snapshot without syncing (offline)
#
# Needs the VPN (host `mpi`). Checkpoints (*.pt) and agent workspaces' data are skipped;
# re-running only fetches what changed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${REMOTE:-mpi}"
# the mpi backend's output_folder (src/cluster/backends.yaml, ${root}/evaluation_output):
# the remote's own $USER, which differs from this machine's. Set REMOTE_DIRS if your
# site.yaml puts the mpi site's root elsewhere.
REMOTE_DIRS="${REMOTE_DIRS:-$(ssh -o BatchMode=yes "$REMOTE" 'echo /fast/$USER/scalingbench/evaluation_output')}"
SNAPSHOT="${SNAPSHOT:-$ROOT/evaluation_snapshot}"
PORT="${PORT:-8000}"
PY="${PY:-$ROOT/../scalingbench/.venv/bin/python}"
[ -x "$PY" ] || PY=python3

mkdir -p "$SNAPSHOT"
if [ -z "${NO_SYNC:-}" ]; then
  for d in $REMOTE_DIRS; do
    echo "syncing $REMOTE:$d -> $SNAPSHOT"
    rsync -az \
      -e "ssh -q -o BatchMode=yes -o ConnectTimeout=20 -o RemoteCommand=none -o RequestTTY=no" \
      --exclude '*.pt' --exclude 'workspace/data/' --exclude '__pycache__/' \
      "$REMOTE:$d/" "$SNAPSHOT/" || echo "warning: could not sync $d (skipped)" >&2
  done
  date -u +%Y-%m-%dT%H:%M:%SZ > "$SNAPSHOT/.snapshot_utc"
fi

echo "snapshot from $(cat "$SNAPSHOT/.snapshot_utc" 2>/dev/null || echo unknown)"
exec "$PY" "$ROOT/src/visualization/server.py" "$SNAPSHOT" --port "$PORT"
