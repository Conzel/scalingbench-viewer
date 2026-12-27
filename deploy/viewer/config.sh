# Shared settings for the viewer's cloud scripts. Override any of them in the environment.
# PROJECT and BUCKET must be globally unique: change the defaults before the first setup.
PROJECT="${PROJECT:-scalingbench-viewer-6kyk6}"
REGION="${REGION:-europe-west1}"
BUCKET="${BUCKET:-scalingbench-runs-6kyk6}"
SERVICE="${SERVICE:-scalingbench-viewer-6kyk6}"
VIEWER_SA="${VIEWER_SA:-sb-viewer@${PROJECT}.iam.gserviceaccount.com}"
SECRET="${SECRET:-viewer-password}"
