#!/usr/bin/env bash
# Set (or change) the viewer's password, kept in Secret Manager as $SECRET. With no argument a
# random one is generated. Changing it signs everyone out; deploy.sh must have run with the
# secret at least once (it reads the latest version at each instance start).
#
#   deploy/viewer/set_password.sh              # random
#   deploy/viewer/set_password.sh 'my phrase'  # chosen
#
# Read it back with: gcloud secrets versions access latest --secret $SECRET --project $PROJECT
set -euo pipefail
source "$(dirname "$0")/config.sh"
PASSWORD="${1:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')}"

gcloud services enable secretmanager.googleapis.com --project "$PROJECT"
gcloud secrets describe "$SECRET" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud secrets create "$SECRET" --project "$PROJECT" --replication-policy automatic >/dev/null
printf '%s' "$PASSWORD" |
  gcloud secrets versions add "$SECRET" --project "$PROJECT" --data-file=- >/dev/null
gcloud secrets add-iam-policy-binding "$SECRET" --project "$PROJECT" \
  --member "serviceAccount:$VIEWER_SA" --role roles/secretmanager.secretAccessor >/dev/null
# running instances keep the old password until they restart: roll a new revision if deployed
if gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" >/dev/null 2>&1; then
  gcloud run services update "$SERVICE" --project "$PROJECT" --region "$REGION" \
    --update-env-vars "PASSWORD_SET_AT=$(date -u +%Y%m%dT%H%M%SZ)" >/dev/null
fi
echo "password set; read it with: gcloud secrets versions access latest --secret $SECRET --project $PROJECT"
