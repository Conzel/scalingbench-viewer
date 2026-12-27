#!/usr/bin/env python3
"""Freeze the trace viewer into one stand-alone HTML file.

Crawls every API response the viewer can ask for from a running server
(``scripts/view_snapshot.sh``), embeds them together with app.css/app.js, and
replaces ``fetch`` with a lookup into that table. The result opens offline from disk.

    python scripts/export_snapshot_html.py                      # server on :8000 -> snapshot.html
    python scripts/export_snapshot_html.py --base http://127.0.0.1:8080 -o out.html
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse

STATIC = Path(__file__).resolve().parents[1] / "src" / "visualization" / "static"


def key_of(url: str) -> str:
    """Canonical lookup key: path + sorted, decoded query (mirrored in the JS shim)."""
    u = urlparse(url)
    q = sorted(parse_qsl(u.query, keep_blank_values=True))
    return u.path + ("?" + "&".join(f"{k}={v}" for k, v in q) if q else "")


class Crawler:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.data: dict[str, dict] = {}

    def get(self, route: str, **params) -> dict | None:
        url = route + ("?" + urlencode(params) if params else "")
        try:
            with urllib.request.urlopen(self.base + url, timeout=120) as r:
                body, status = r.read(), r.status
        except urllib.error.HTTPError as e:
            body, status = e.read(), e.code
        try:
            payload = json.loads(body)
        except ValueError:
            payload = {"error": body[:200].decode(errors="replace")}
        self.data[key_of(url)] = {"status": status, "body": payload}
        return payload if status == 200 else None


def crawl(c: Crawler) -> None:
    c.get("/api/info")
    lst = c.get("/api/rollouts")
    if lst is None:
        sys.exit(f"error: {c.base}/api/rollouts did not answer; is the server running?")
    for r in lst["rollouts"]:
        rid = r["id"]
        print(f"  {rid}", file=sys.stderr)
        info = c.get("/api/rollout", id=rid) or {}
        c.get("/api/trace", id=rid)
        c.get("/api/metrics", id=rid)
        for f in info.get("files", []):
            c.get("/api/file", id=rid, path=f["path"])
        sc = c.get("/api/scoring", id=rid) or {}
        for s in sc.get("seeds", []) or []:
            seed = s.get("seed")
            if seed is None:
                continue
            c.get("/api/coord", id=rid, seed=str(seed))
            for log in ("stdout.log", "stderr.log"):
                c.get("/api/file", id=rid, area="scoring", path=f"seed_{seed}/{log}")
        j = c.get("/api/judge", id=rid) or {}
        c.get("/api/trace", id=rid, area="verification")
        paths = {f["path"] for f in j.get("files", []) or []}
        if j.get("prompt"):
            paths.add(j["prompt"])
        for p in sorted(paths):
            c.get("/api/file", id=rid, area="verification", path=p)


SHIM = """<script>
"use strict";
window.__SNAPSHOT__ = JSON.parse(document.getElementById("snapshot-data").textContent);
(function () {
  const realFetch = window.fetch;
  const keyOf = (path) => {
    const u = new URL(path, "http://snapshot.local");
    const q = [...u.searchParams.entries()].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
    return u.pathname + (q.length ? "?" + q.map(([k, v]) => k + "=" + v).join("&") : "");
  };
  window.fetch = async (path, opts) => {
    if (typeof path === "string" && path.startsWith("/api/")) {
      const hit = window.__SNAPSHOT__[keyOf(path)];
      const status = hit ? hit.status : 404;
      const body = hit ? hit.body : { error: "not included in this snapshot" };
      return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
    }
    return realFetch(path, opts);
  };
})();
</script>"""


def build(data: dict, base: str) -> str:
    html = (STATIC / "index.html").read_text()
    css = (STATIC / "app.css").read_text()
    js = (STATIC / "app.js").read_text()
    # </script> inside JSON would end the tag early; "<\\/" is still valid JSON.
    blob = json.dumps(data, separators=(",", ":"), default=str).replace("</", "<\\/")
    html = html.replace(
        '<link rel="stylesheet" href="/static/app.css">', "<style>\n" + css + "\n</style>"
    )
    html = html.replace(
        '<script src="/static/app.js"></script>',
        f'<script type="application/json" id="snapshot-data">{blob}</script>\n'
        + SHIM
        + "\n<script>\n"
        + js.replace("</script", "<\\/script")
        + "\n</script>",
    )
    assert "/static/" not in html.split("<script")[0], "stylesheet was not inlined"
    return html


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base", default="http://127.0.0.1:8000", help="running viewer server")
    ap.add_argument("-o", "--output", type=Path, default=Path("snapshot.html"))
    a = ap.parse_args()
    c = Crawler(a.base)
    print(f"crawling {c.base}", file=sys.stderr)
    crawl(c)
    html = build(c.data, c.base)
    a.output.write_text(html)
    bad = sum(1 for v in c.data.values() if v["status"] != 200)
    print(
        f"wrote {a.output} ({len(html) / 1e6:.1f} MB, {len(c.data)} responses, {bad} non-200)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
