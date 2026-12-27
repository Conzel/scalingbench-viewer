#!/usr/bin/env bash
# Let a co-worker upload: creates the service account sb-upload-<cluster user>, which may read the
# bucket and write only under runs/<cluster user>/, and writes its key to
# ./sb-upload-<cluster user>.json (mode 600). Hand them the key privately; on the cluster it goes
# to /fast/<user>/gcloud-config/ (mode 600) and sync_runs.sh uses it as KEY_FILE.
# Looking at the viewer needs no account: the link and the password (set_password.sh).
#
#   deploy/viewer/grant_access.sh their_cluster_username
set -euo pipefail
source "$(dirname "$0")/config.sh"
CLUSTER_USER="${1:?their username on the cluster (\$USER)}"
SA_NAME="sb-upload-$(echo "$CLUSTER_USER" | tr -c 'a-z0-9\n' '-' | cut -c1-20)"
SA="$SA_NAME@$PROJECT.iam.gserviceaccount.com"

gcloud iam service-accounts describe "$SA" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$SA_NAME" --project "$PROJECT" \
    --display-name "cluster uploads for $CLUSTER_USER" >/dev/null
# Without this binding rclone cannot list the bucket and every upload fails, so give up
# loudly. --condition=None: the policy already holds conditional bindings (own-runs-*), and
# gcloud refuses an unconditional one without it when not interactive. The retry covers a
# new account taking a while to become visible to IAM.
viewer=false
for i in $(seq 1 18); do
  if gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
    --member "serviceAccount:$SA" --role roles/storage.objectViewer --condition=None \
    >/dev/null 2>&1; then
    viewer=true
    break
  fi
  sleep 10
done
if [ "$viewer" != true ]; then
  echo "could not grant $SA read access to gs://$BUCKET; rerun this script in a minute" >&2
  exit 1
fi
# listing the bucket is bucket-wide, so reading is unconditional; writing is limited to their folder
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$SA" --role roles/storage.objectUser \
  --condition "expression=resource.name.startsWith('projects/_/buckets/$BUCKET/objects/runs/$CLUSTER_USER/'),title=own-runs-$CLUSTER_USER" \
  </dev/null >/dev/null

KEY="./$SA_NAME.json"
(umask 077; gcloud iam service-accounts keys create "$KEY" --iam-account "$SA" >/dev/null)
echo "$SA may write gs://$BUCKET/runs/$CLUSTER_USER/"
echo "upload key: $KEY  (send it privately, then delete it here)"
