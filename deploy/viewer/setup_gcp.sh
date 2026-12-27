#!/usr/bin/env bash
# One-time setup of the viewer's Google Cloud project. Run on your laptop after `gcloud auth login`.
#
#   BILLING_ACCOUNT=XXXXXX-XXXXXX-XXXXXX deploy/viewer/setup_gcp.sh
#
# Creates the project, links billing, turns on the APIs, creates the bucket (private, EU) and the
# service account the viewer reads it as, and sets a budget alert. Safe to re-run.
# The budget only ALERTS by email; it does not stop spending. It counts usage before credits
# (e.g. the free-trial credit), so it warns about real usage even while credits pay for it.
set -euo pipefail
source "$(dirname "$0")/config.sh"
: "${BILLING_ACCOUNT:?set BILLING_ACCOUNT (gcloud billing accounts list)}"
BUDGET="${BUDGET:-5}"  # in the billing account's currency (EUR for a German account)

gcloud projects describe "$PROJECT" >/dev/null 2>&1 || gcloud projects create "$PROJECT"
gcloud billing projects link "$PROJECT" --billing-account "$BILLING_ACCOUNT"
gcloud config set project "$PROJECT"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com storage.googleapis.com billingbudgets.googleapis.com

gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1 ||
  gcloud storage buckets create "gs://$BUCKET" --location "$REGION" \
    --uniform-bucket-level-access --public-access-prevention

gcloud iam service-accounts describe "$VIEWER_SA" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "${VIEWER_SA%%@*}" --display-name "scalingbench viewer (read-only)"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$VIEWER_SA" --role roles/storage.objectViewer >/dev/null

if ! gcloud billing budgets list --billing-account "$BILLING_ACCOUNT" \
     --format 'value(displayName)' | grep -qx "$PROJECT budget"; then
  gcloud billing budgets create --billing-account "$BILLING_ACCOUNT" \
    --display-name "$PROJECT budget" --budget-amount "$BUDGET" \
    --filter-projects "projects/$PROJECT" --credit-types-treatment exclude-all-credits \
    --threshold-rule percent=0.5 --threshold-rule percent=0.9 --threshold-rule percent=1.0
fi
echo "done: project $PROJECT, bucket gs://$BUCKET, viewer account $VIEWER_SA"
