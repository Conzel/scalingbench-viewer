#!/usr/bin/env bash
# Build and deploy the viewer to Cloud Run (scales to zero), with the bucket's runs/ folder
# mounted read-only at /data. The URL is public; the viewer itself asks for the password in
# Secret Manager (set_password.sh, run it first). Run after setup_gcp.sh.
set -euo pipefail
# --no-cpu-throttling: the rollout list is rescanned in a background thread, which a throttled
# instance (CPU only during requests) would starve. Billed while an instance is up; it still
# scales to zero when nobody looks.
source "$(dirname "$0")/config.sh"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# the shipped problem configs come from a scalingbench checkout (main, pulled)
SB="${SCALINGBENCH_REPO:-$ROOT/../scalingbench}"
[ -d "$SB/problems" ] || { echo "no scalingbench checkout at $SB (set SCALINGBENCH_REPO)" >&2; exit 1; }

# stage only what the image needs: the viewer and the shipped problem configs (~1 MB)
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/src" "$STAGE/problems"
cp "$(dirname "$0")/Dockerfile" "$STAGE/"
rsync -a --exclude tests --exclude __pycache__ "$ROOT/src/visualization" "$STAGE/src/"
git -C "$SB" rev-parse HEAD > "$STAGE/problems/SCALINGBENCH_COMMIT"
(cd "$SB" && find problems -name config.json -print0 | xargs -0 -I{} rsync -R {} "$STAGE/")

gcloud run deploy "$SERVICE" --project "$PROJECT" --region "$REGION" --source "$STAGE" \
  --allow-unauthenticated --set-secrets "VIEWER_PASSWORD=$SECRET:latest" \
  --service-account "$VIEWER_SA" \
  --execution-environment gen2 --cpu 1 --memory 512Mi --min-instances 0 --max-instances 2 \
  --no-cpu-throttling --cpu-boost \
  --add-volume "name=runs,type=cloud-storage,bucket=$BUCKET,readonly=true,mount-options=implicit-dirs;only-dir=runs" \
  --add-volume-mount volume=runs,mount-path=/data
URL="$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')"
echo
echo "viewer: $URL  (password: gcloud secrets versions access latest --secret $SECRET --project $PROJECT)"
