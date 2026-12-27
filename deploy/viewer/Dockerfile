# The trace viewer, serving the shared bucket mounted read-only at /data
# (layout /data/<user>/<run>/rollout_<n>/<problem>/...). Built by deploy.sh from a staged folder.
FROM python:3.12-slim
RUN pip install --no-cache-dir pyyaml==6.0.2
WORKDIR /app
COPY src/visualization/ src/visualization/
COPY problems/ problems/
# the staged problems/ stands in for a scalingbench checkout
ENV PYTHONUNBUFFERED=1 SCALINGBENCH_REPO=/app
# Cloud Run sets PORT; the list is cached for 60 s so page loads do not re-walk the bucket
CMD exec python src/visualization/server.py /data --by-user --cache-seconds 60 --host 0.0.0.0 --port "${PORT:-8080}"
