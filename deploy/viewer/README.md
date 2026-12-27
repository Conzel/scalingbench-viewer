# Shared trace viewer on Google Cloud

Everyone's runs go to one private bucket, at `gs://$BUCKET/runs/<cluster user>/<run>/...`. The
trace viewer (`src/visualization/server.py --by-user`) runs on Cloud Run with that folder
mounted read-only. The link is public, but the viewer asks for a password: there's one shared
password, kept in Secret Manager. The service scales to zero when nobody is using it, so it
should stay within the free tier. A cold start takes a few seconds.

Settings are in `config.sh`. Change `PROJECT` and `BUCKET` before the first setup, because both
names must be globally unique.

## Once (owner, on the laptop)

1. Install gcloud (`brew install --cask google-cloud-sdk`), then run `gcloud auth login`.
2. Create a billing account at https://console.cloud.google.com/billing and note its ID
   (`gcloud billing accounts list`).
3. `BILLING_ACCOUNT=... deploy/viewer/setup_gcp.sh` creates the project, APIs, bucket, the
   read-only viewer service account and a budget alert (5 in the account's currency). The
   budget counts usage before credits, so it warns even while trial credit pays. It only alerts
   by email; it does not stop spending.
4. `deploy/viewer/set_password.sh` sets a random password. To choose one, pass it as an argument.
5. `deploy/viewer/deploy.sh` builds the image in Cloud Build, deploys it, and prints the link.

Run `deploy.sh` again after any change to the viewer.

The Architecture tab reads pre-generated files, `src/visualization/architecture/<problem>.json`,
because the image has no torch. They are committed and ship with the viewer. After changing a
model (`problems/<p>/model.py`, `config.json` or `src/scaled_model_factory.py`), regenerate them
before deploying (CPU only, a few seconds, no data needed):

```
.venv/bin/python src/visualization/build_architecture.py
```

`src/visualization/tests/test_architecture.py` fails while a committed file is stale.

## Looking at runs

Open the link and enter the password. Keep "Remember me" checked to stay signed in for 30 days.
Nobody needs gcloud or a Google account for this.

- Show the password: `gcloud secrets versions access latest --secret viewer-password --project <PROJECT>`
- Change it, which signs everyone out: `deploy/viewer/set_password.sh 'new password'`
- Sign out in a browser: open `<link>/logout`

## Uploading runs (per co-worker)

Runs upload themselves while they run. Each pipeline stage (evaluation, verification, scoring)
copies its own folder to the bucket every 5 minutes and once more when it ends
(`src/pipeline/upload.py`). This happens in the stage process on the compute node, outside the
agent's container. It's set in the backend's `upload:` block in `src/cluster/backends.yaml`; delete
that block to stop uploading.

MPI-IS compute nodes have no internet, so the upload goes through a second proxy on a login node.
That proxy only lets Google's upload hosts through and has its own token, which the agent never
gets. The agent's own proxy still allows only the Anthropic API.

1. Owner: `deploy/viewer/grant_access.sh <their cluster user>` creates an upload account that can
   read all runs and write only under `runs/<their cluster user>/`. Its key is written to
   `./sb-upload-<user>.json`: send it privately, then delete your copy.
2. Co-worker, once on the cluster:
   - Put the key at `/fast/<user>/gcloud-config/sb-upload-key.json` and run `chmod 600` on it.
   - Install rclone, which is a single file: download
     `https://downloads.rclone.org/rclone-current-linux-amd64.zip` and unzip `rclone` into
     `/fast/<user>/bin/`.
3. On the login node, next to the API proxy (in the same tmux), start the upload proxy:
   ```
   python src/pipeline/api_proxy.py serve --bind <login eth0 address> \
     --state /fast/$USER/scalingbench/proxy-upload/proxy.json \
     --allow oauth2.googleapis.com:443 --allow storage.googleapis.com:443
   ```
   If it isn't running, the stages still run; they print a warning on stderr and try again in
   5 minutes.

`sync_runs.sh` is still there for runs that were never uploaded, or to catch up after the
upload proxy was down. Run it on the login node:
```
KEY_FILE=/fast/<user>/gcloud-config/sb-upload-key.json deploy/viewer/sync_runs.sh
```
`DRY=1` shows what would be uploaded, without uploading.

Only new or changed files are uploaded, and nothing in the bucket is ever deleted.

### Keeping runs out of the viewer

List run names, one per line, in `exclude_runs.txt` next to `sync_runs.sh`. The sync then never
uploads them. This only applies to `sync_runs.sh`: to keep a new run out, start it with a backend
that has no `upload:` block. To remove a run that's already uploaded, also delete it from the bucket:
`gcloud storage rm -r gs://<BUCKET>/runs/<user>/<run>/`.

### Don't use gcloud on the cluster

Started from `/fast`, gcloud took more than ten minutes just to start up, and its SQLite files fail
on Lustre with "disk I/O error". Its default worker pool also went past the login nodes' limit of
100 tasks per user (threads count). That locked the user out of new ssh sessions on that node
("exec request failed on channel 0").

## Notes

- Uploads use the same rules as `scripts/view_snapshot.sh`: `*.pt` files, `workspace/data/` and
  `__pycache__` are left out. A run comes to roughly 3 to 12 MB.
- The viewer caches the run list for 60 s, so a newly uploaded run can take up to a minute to
  appear.
- It also caches the answers for rollouts whose stages have all ended. If such a rollout changes
  afterwards, for example a failed one that gets repaired, the viewer keeps showing the old state
  until the service restarts:
  `gcloud run services update <SERVICE> --region <REGION> --update-env-vars RESTARTED_AT=$(date +%s)`.
- A run's "stalled" state depends on file modification times as the bucket mount reports them.
  While a run is still being uploaded, those times reflect the last upload, so they lag by up
  to 5 minutes.
- Costs: https://console.cloud.google.com/billing. Untick credits in the report's filters to see
  real usage.
