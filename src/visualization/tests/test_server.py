"""Tests for the trace viewer: reading an output folder and serving it safely."""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server  # noqa: E402


def _rec(**kw):
    return json.dumps(kw) + "\n"


@pytest.fixture
def out(tmp_path):
    """An output folder with one finished and one running rollout."""
    root = tmp_path / "out"
    for run, state in (("run_a", "succeeded"), ("run_b", "running")):
        ev = root / run / "rollout_0" / "moe_allscaling" / "evaluation"
        (ev / "agent_history").mkdir(parents=True)
        (root / run / "run_definition.yaml").write_text(
            yaml.safe_dump(
                {
                    "evaluation": {
                        "agent": {"model": "m", "effort": "high"},
                        "resources": {"hours": 5},
                    }
                }
            )
        )
        (ev / "status.yaml").write_text(
            yaml.safe_dump({"state": state, "agent_started_utc": "2026-11-04T10:00:00+00:00"})
        )
        (ev / "agent_history" / "stream.jsonl").write_text(
            _rec(
                type="system",
                subtype="init",
                model="m",
                cwd="/workspace",
                tools=["Bash"],
                timestamp="2026-11-04T10:00:00Z",
            )
            + _rec(type="system", subtype="thinking_tokens", estimated_tokens_delta=40)
            + _rec(
                type="assistant",
                timestamp="2026-11-04T10:00:05Z",
                parent_tool_use_id=None,
                message={
                    "id": "m1",
                    "usage": {"output_tokens": 3},
                    "content": [
                        {"type": "thinking", "thinking": ""},
                        {"type": "text", "text": "Looking at the config."},
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {"command": "cat config.json"},
                        },
                    ],
                },
            )
            + _rec(
                type="user",
                timestamp="2026-11-04T10:00:06Z",
                parent_tool_use_id=None,
                message={
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "is_error": False,
                            "content": '{"tensors": {}}',
                        }
                    ]
                },
            )
            + _rec(
                type="assistant",
                timestamp="2026-11-04T10:00:07Z",
                parent_tool_use_id="t1",
                message={
                    "id": "m2",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t2",
                            "name": "Read",
                            "input": {"file_path": "x"},
                        }
                    ],
                },
            )
            + "not json\n"
        )
        if state == "succeeded":
            (ev / "metadata.yaml").write_text(
                yaml.safe_dump(
                    {
                        "turns": 2,
                        "tool_calls": 2,
                        "token_usage": {"tokens_out": 99, "cost_usd": 1.5},
                    }
                )
            )
            shipped = json.loads(
                (server.REPO / "problems" / "moe_allscaling" / "config.json").read_text()
            )
            first = next(k for k in shipped["tensors"] if not k.startswith("_"))
            shipped["tensors"][first]["lr_mult"] = 0.5
            (ev / "solution.json").write_text(json.dumps(shipped))
            (ev / "workspace").mkdir()
            (ev / "workspace" / "WRITEUP.md").write_text("# derivation\n")
    return root


def test_rollouts_summarise_finished_and_live_runs(out):
    rows = {r["run"]: r for r in server.rollouts(out)}
    assert rows["run_a"]["id"] == "run_a/0/moe_allscaling"
    assert (
        rows["run_a"]["turns"] == 2
        and rows["run_a"]["cost_usd"] == 1.5
        and rows["run_a"]["tokens_out"] == 99
    )
    live = rows["run_b"]
    assert live["state"] == "running" and live["turns"] == 2 and live["tool_calls"] == 2
    assert live["tokens_out"] is None, (
        "a live stream's usage is partial; it must not be shown as a total"
    )
    assert live["budget_h"] == 5 and live["model"] == "m"


def test_a_silent_running_rollout_is_shown_as_stalled(out):
    stream = (
        out
        / "run_b"
        / "rollout_0"
        / "moe_allscaling"
        / "evaluation"
        / "agent_history"
        / "stream.jsonl"
    )
    old = time.time() - server.STALE_AFTER_S - 60
    os.utime(stream, (old, old))
    rows = {r["run"]: r for r in server.rollouts(out)}
    assert rows["run_b"]["state"] == "stalled"


def test_trace_pairs_calls_with_results_and_marks_subagents(out):
    tr = server.trace_events(
        out
        / "run_a"
        / "rollout_0"
        / "moe_allscaling"
        / "evaluation"
        / "agent_history"
        / "stream.jsonl"
    )
    kinds = [e["kind"] for e in tr["events"]]
    assert kinds == ["init", "thinking", "text", "tool_call", "tool_call"]
    think = tr["events"][1]
    assert think["tokens"] == 40, "thinking_tokens estimates attach to the next thinking block"
    first, second = tr["events"][3], tr["events"][4]
    assert first["result"]["text"] == '{"tensors": {}}' and first["result"]["is_error"] is False
    assert second["parent"] == "t1" and second["result"] is None  # a subagent's call, still running


def test_an_agy_trace_reads_like_claude_codes(tmp_path):
    ev = tmp_path / "evaluation"
    (ev / "agent_history").mkdir(parents=True)
    (ev / "status.yaml").write_text(
        "agent_started_utc: '2026-12-25T00:00:00+00:00'\nfinished_utc: '2026-12-25T00:00:10+00:00'\n"
    )

    def step(i, kind, state, **kw):
        return _rec(
            event="step_update",
            step_update={"step_index": i, "step_type": kind, "state": state, **kw},
        )

    call = {"name": "run_command", "parameters": {"CommandLine": "ls"}}
    (ev / "agent_history" / "stream.jsonl").write_text(
        _rec(event="init", init={"model": "gemini-4-neon", "cwd": "/workspace", "tools": ["a"]})
        + step(0, "user_input", "DONE")
        + step(
            1,
            "agent_response",
            "DONE",
            duration_seconds=4,
            usage={"output_tokens": 7, "thinking_tokens": 3},
        )
        + step(2, "tool", "ACTIVE", tool_name="run_command", tool_info=call)
        + step(
            2,
            "tool",
            "DONE",
            duration_seconds=16,
            tool_name="run_command",
            tool_info={**call, "output": "ok"},
        )
        + step(3, "agent_response", "ACTIVE", text_delta="Do")
        + step(
            3,
            "agent_response",
            "DONE",
            text_delta="ne.",
            duration_seconds=20,
            usage={"output_tokens": 2},
        )
        + _rec(event="result", result={"status": "SUCCESS", "response": "Done."})
    )
    tr = server.trace_events(ev / "agent_history" / "stream.jsonl")
    assert [e["kind"] for e in tr["events"]] == [
        "init",
        "thinking",
        "tool_call",
        "text",
        "result",
    ]
    assert tr["events"][0]["model"] == "gemini-4-neon" and tr["events"][1]["tokens"] == 3
    tool = tr["events"][2]
    assert tool["input"] == {"CommandLine": "ls"} and tool["result"]["text"] == "ok"
    assert tr["events"][3]["text"] == "Done."
    # 40 s of steps in a 10 s rollout: scaled to end at the rollout's end
    assert tr["events"][-1]["t"] - tr["t0"] == pytest.approx(10)
    assert tr["summary"]["turns"] == 2 and tr["summary"]["tool_calls"] == 1
    assert tr["summary"]["tokens_out"] == 9


def test_solution_diff_marks_changed_entries(out):
    ev = out / "run_a" / "rollout_0" / "moe_allscaling" / "evaluation"
    d = server.solution_diff(ev, "moe_allscaling")
    changed = [r for r in d["rows"] if r["changed"]]
    assert (
        d["available"]
        and len(changed) == 1
        and changed[0]["key"] == "lr_mult"
        and changed[0]["submitted"] == 0.5
    )
    assert d["scored"] is False and "gold" not in changed[0]
    # the gold comes from gold_check/ (written when the agent finished), else scoring/
    row = changed[0]
    (ev.parent / "gold_check").mkdir(exist_ok=True)
    (ev.parent / "gold_check" / "exponents_match.yaml").write_text(
        yaml.safe_dump(
            {
                "rows": [
                    {
                        "tensor": row["tensor"],
                        "key": row["key"],
                        "submitted": 0.5,
                        "gold": 1.0,
                        "match": False,
                    }
                ]
            }  # fmt: skip
        )
    )
    d = server.solution_diff(ev, "moe_allscaling")
    got = next(r for r in d["rows"] if (r["tensor"], r["key"]) == (row["tensor"], row["key"]))
    assert d["scored"] and got["gold"] == 1.0 and got["match"] is False


@pytest.fixture
def live_server(out):
    srv = server.make_server(out, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_the_api_serves_the_folder(live_server):
    status, body = _get(live_server + "/api/rollouts")
    assert status == 200 and len(json.loads(body)["rollouts"]) == 2
    status, body = _get(
        live_server + "/api/file?id=run_a/0/moe_allscaling&path=workspace/WRITEUP.md"
    )
    assert status == 200 and json.loads(body)["text"] == "# derivation\n"
    assert _get(live_server + "/")[0] == 200 and _get(live_server + "/static/app.js")[0] == 200


@pytest.mark.parametrize(
    "path",
    [
        "/api/file?id=run_a/0/moe_allscaling&path=../../../../../../etc/passwd",
        "/api/file?id=run_a/0/moe_allscaling&path=/etc/passwd",
        "/api/trace?id=../../..",
        "/api/trace?id=run_a/0/../../x",
        "/static/../server.py",
    ],
)
def test_nothing_outside_the_folder_is_served(live_server, path):
    assert _get(live_server + path)[0] == 404


# --------------------------------------------------------------------------- #
# A shared folder with one subfolder per user (--by-user)
# --------------------------------------------------------------------------- #


@pytest.fixture
def shared(out, tmp_path):
    """The same two runs, uploaded by two people: <user>/<run>/rollout_0/..."""
    root = tmp_path / "shared"
    (root / "alice").mkdir(parents=True)
    (root / "bob").mkdir()
    (out / "run_a").rename(root / "alice" / "run_a")
    (out / "run_b").rename(root / "bob" / "run_a")  # the same run name, another user
    return root


def test_rollouts_by_user_carry_the_user_in_the_id(shared):
    rows = sorted(server.rollouts(shared, by_user=True), key=lambda r: r["id"])
    assert [r["id"] for r in rows] == ["alice/run_a/0/moe_allscaling", "bob/run_a/0/moe_allscaling"]
    assert [r["user"] for r in rows] == ["alice", "bob"] and rows[0]["run"] == "run_a"
    assert server.rollouts(shared) == [], "the flat layout must not pick up user folders"


@pytest.fixture
def shared_server(shared):
    srv = server.make_server(shared, "127.0.0.1", 0, by_user=True, cache_s=60)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", shared
    srv.shutdown()


def test_copies_of_one_rollout_are_one_row(shared, monkeypatch):
    """bob scored alice's run (same run_id) and uploaded only its scoring: one row, alice's."""
    alice = shared / "alice" / "run_a"
    (alice / "run_definition.yaml").write_text(yaml.safe_dump({"run_id": "r1"}))
    bob = shared / "bob" / "run_a"
    (bob / "run_definition.yaml").write_text(yaml.safe_dump({"run_id": "r1"}))
    import shutil

    shutil.rmtree(bob / "rollout_0" / "moe_allscaling" / "evaluation")
    sc = bob / "rollout_0" / "moe_allscaling" / "scoring"
    sc.mkdir()
    (sc / "scores.yaml").write_text(yaml.safe_dump({"score": 0.5, "flatness": 0.4}))
    rows = server.rollouts(shared, by_user=True)
    assert len(rows) == 1
    r = rows[0]
    assert r["id"] == "alice/run_a/0/moe_allscaling" and r["user"] == "alice"
    assert r["scoring_id"] == "bob/run_a/0/moe_allscaling" and r["flatness"] == 0.4
    # a copy holding only the gold check (not scored yet) still lends its X
    import shutil as _sh

    _sh.rmtree(sc)
    gc = bob / "rollout_0" / "moe_allscaling" / "gold_check"
    gc.mkdir()
    (gc / "exponent_check.yaml").write_text(
        yaml.safe_dump({"exponent_correctness": 0.6, "entries": 5, "misses": 2})
    )
    (r,) = server.rollouts(shared, by_user=True)
    assert r["exponent_correctness"] == 0.6 and r["groups_ok"] == 3
    sc.mkdir()
    (sc / "scores.yaml").write_text(yaml.safe_dump({"score": 0.5, "flatness": 0.4}))
    srv = server.make_server(shared, "127.0.0.1", 0, by_user=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        body = json.loads(_get(url + "/api/scoring?id=alice/run_a/0/moe_allscaling")[1])
        assert body["available"] and body["scores"]["score"] == 0.5
    finally:
        srv.shutdown()


def test_the_api_serves_a_shared_folder(shared_server):
    url, _ = shared_server
    assert json.loads(_get(url + "/api/info")[1])["by_user"] is True
    status, body = _get(url + "/api/rollouts")
    assert status == 200 and len(json.loads(body)["rollouts"]) == 2
    status, body = _get(url + "/api/file?id=alice/run_a/0/moe_allscaling&path=workspace/WRITEUP.md")
    assert status == 200 and json.loads(body)["text"] == "# derivation\n"
    assert _get(url + "/api/rollout?id=bob/run_a/0/moe_allscaling")[0] == 200
    # a three-part id is not a rollout here, and a user part cannot climb out
    assert _get(url + "/api/rollout?id=run_a/0/moe_allscaling")[0] == 404
    assert _get(url + "/api/rollout?id=../run_a/0/moe_allscaling")[0] == 404
    assert _get(url + "/api/rollout?id=..%2F..%2Fx/run_a/0/moe_allscaling")[0] == 404


def test_the_rollout_list_is_cached(shared_server):
    url, root = shared_server
    assert len(json.loads(_get(url + "/api/rollouts")[1])["rollouts"]) == 2
    (root / "carol").mkdir()
    (root / "alice" / "run_a").rename(root / "carol" / "run_a")
    assert len(json.loads(_get(url + "/api/rollouts")[1])["rollouts"]) == 2, "served from cache"
    assert {r["user"] for r in server.rollouts(root, by_user=True)} == {"bob", "carol"}


def test_a_stale_rollout_list_is_answered_at_once_and_rescanned_behind(shared, monkeypatch):
    srv = server.make_server(shared, "127.0.0.1", 0, by_user=True, cache_s=0.01)
    handler = srv.RequestHandlerClass
    assert len(handler._rollout_list(handler)) == 2  # the first scan waits
    (shared / "carol").mkdir()
    (shared / "alice" / "run_a").rename(shared / "carol" / "run_a")
    time.sleep(0.05)
    real, scans = server.rollouts, []

    def slow(*a, **kw):
        scans.append(1)
        time.sleep(0.3)
        return real(*a, **kw)

    monkeypatch.setattr(server, "rollouts", slow)
    t = time.monotonic()
    old = handler._rollout_list(handler)
    assert time.monotonic() - t < 0.2, "a stale list must not wait for the rescan"
    assert {r["user"] for r in old} == {"alice", "bob"}
    handler._rollout_list(handler)  # a rescan is running: no second one
    for _ in range(50):
        if not handler._cache.get("scanning"):
            break
        time.sleep(0.05)
    assert len(scans) == 1
    assert {r["user"] for r in handler._cache["data"]} == {"bob", "carol"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _req(url, data=None, headers=None):
    """(status, headers) without following redirects."""
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with opener.open(req) as r:
            return r.status, r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.headers


@pytest.fixture
def guarded(out):
    srv = server.make_server(out, "127.0.0.1", 0, password="s3cret")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_without_the_password_nothing_is_served(guarded):
    assert _req(guarded + "/")[0] == 303, "the page sends a browser to the login form"
    assert _req(guarded + "/login")[0] == 200
    for path in ("/static/app.js", "/api/rollouts", "/api/file?id=run_a/0/moe_allscaling&path=x"):
        assert _req(guarded + path)[0] == 401
    wrong = base64.b64encode(b"x:wrong").decode()
    assert _req(guarded + "/api/rollouts", headers={"Authorization": "Basic " + wrong})[0] == 401
    status, _ = _req(guarded + "/login", data=b"password=wrong&remember=1")
    assert status == 401


def test_the_login_cookie_and_basic_auth_both_work(guarded):
    status, headers = _req(guarded + "/login", data=b"password=s3cret&remember=1")
    cookie = headers["Set-Cookie"]
    assert status == 303 and "HttpOnly" in cookie and "Max-Age=2592000" in cookie
    jar = {"Cookie": cookie.split(";")[0]}
    for path in ("/", "/static/app.js", "/api/rollouts"):
        assert _req(guarded + path, headers=jar)[0] == 200
    # without "remember me" the cookie lasts only for the browser session
    _, headers = _req(guarded + "/login", data=b"password=s3cret")
    assert "Max-Age" not in headers["Set-Cookie"]
    # a forged or tampered cookie is refused
    name, value = jar["Cookie"].split("=", 1)
    forged = f"{name}={int(value.split('.')[0]) + 999}.{value.split('.')[1]}"
    assert _req(guarded + "/api/rollouts", headers={"Cookie": forged})[0] == 401
    token = base64.b64encode(b"script:s3cret").decode()
    assert _req(guarded + "/api/rollouts", headers={"Authorization": "Basic " + token})[0] == 200


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

SCORER_STDOUT = """\
[1/2] moe_allscaling N256_E8_H128 seed=0
    [moe_allscaling N256_E8_H128 seed0] step 100/200 loss 7.3322
    [moe_allscaling N256_E8_H128 seed0] step 200/200 loss 6.3782
[2/2] moe_allscaling N512_E16_H256 seed=0
    [moe_allscaling N512_E16_H256 seed0] step 100/200 loss 7.2232
loss check: moe_allscaling N2048, 1,000 parameters, 1 tokens/param -> 300 steps x 4 tokens
  step 50/300 loss 5.5000  (2.5 h left)
  step 100/300 loss 5.0000  (2.0 h left)
"""


@pytest.fixture
def scored(out):
    """run_a's rollout with a scoring folder: one seed mid loss check, its sweep finished."""
    sc = out / "run_a" / "rollout_0" / "moe_allscaling" / "scoring"
    sd = sc / "seed_0"
    (sd / "coord_check").mkdir(parents=True)
    (sd / "training").mkdir()
    (sc / "exponents_match.yaml").write_text(
        yaml.safe_dump(
            {
                "perc_exponents_match": 50.0,
                "n_exponents": 2,
                "n_match": 1,
                "not_in_gold": ["wte.wd_exponent"],
                "rows": [
                    {
                        "tensor": "wte",
                        "key": "lr_exponent",
                        "submitted": {"width": 0},
                        "gold": {"width": 0},
                        "match": True,
                    },
                    {
                        "tensor": "wte",
                        "key": "init_var_exponent",
                        "submitted": {"width": -1},
                        "gold": {"width": 0},
                        "match": False,
                    },
                ],
            }
        )
    )
    (sd / "status.yaml").write_text(
        yaml.safe_dump({"state": "running", "host": "g1", "parts": "coord,loss"})
    )
    (sd / "stdout.log").write_text(SCORER_STDOUT)
    (sd / "training" / "losses.csv").write_text(
        "step,loss,grad_norm\n" + "".join(f"{i},{10 - i / 1000},1\n" for i in range(1, 3001))
    )
    for step in (10, 20):
        (sd / "coord_check" / f"coord_check_{step:05d}.yaml").write_text(
            yaml.safe_dump(
                {
                    "step": step,
                    "seed": 0,
                    "axis": "width",
                    "widths": {
                        w: {
                            "heldout_loss": 7.0 - step / 100,
                            "tensors": {"wte": {"act": w * 0.01, "prop": 1.0}},
                        }
                        for w in (256, 512)
                    },
                }
            )
        )
    (sd / "exponents.yaml").write_text(
        yaml.safe_dump(
            [
                {
                    "tensor": "wte",
                    "channel": "act",
                    "exponent": 1.0,
                    "target": 0,
                    "scored": True,
                    "collapsed": False,
                    "note": "",
                }
            ]
        )
    )
    return out


def test_scorer_progress_reads_rungs_and_the_loss_check(scored):
    p = server.scorer_progress(scored / "run_a/rollout_0/moe_allscaling/scoring/seed_0/stdout.log")
    assert [r["label"] for r in p["rungs"]] == ["N256_E8_H128", "N512_E16_H256"]
    assert (
        p["rungs"][0]["steps"] == [[100, 7.3322], [200, 6.3782]] and p["rungs"][0]["total"] == 200
    )
    assert p["rungs"][1]["steps"] == [[100, 7.2232]]
    lc = p["loss_check"]
    assert lc["total"] == 300 and lc["steps"][-1] == [100, 5.0] and lc["eta_h"] == 2.0
    assert lc["header"].startswith("moe_allscaling N2048")


def test_long_loss_curves_are_binned(scored):
    pts = server.training_losses(
        scored / "run_a/rollout_0/moe_allscaling/scoring/seed_0/training/losses.csv", max_points=100
    )
    assert len(pts) == 100 and pts[-1][0] == 3000 and pts[0][1] < 10


def test_coord_series_gathers_every_step(scored):
    c = server.coord_series(scored / "run_a/rollout_0/moe_allscaling/scoring/seed_0")
    assert c["available"] and c["steps"] == [10, 20] and c["widths"] == [256, 512]
    assert c["tensors"]["wte"]["act"]["512"] == [5.12, 5.12]
    assert c["heldout_loss"]["256"] == [6.9, 6.8]
    assert server.coord_series(scored / "nowhere") == {"available": False}


def test_rollouts_carry_the_scoring_summary(scored):
    by = {r["run"]: r for r in server.rollouts(scored)}
    assert by["run_a"]["score_state"] == "running" and by["run_a"]["perc_match"] == 50.0
    assert by["run_b"]["score_state"] is None
    assert (by["run_a"]["n_match"], by["run_a"]["n_exponents"]) == (1, 2)
    assert by["run_b"]["n_match"] is None and by["run_b"]["groups"] is None
    # X and the groups come from exponent_check.yaml: scoring's, else gold_check's (unscored)
    gc = scored / "run_b" / "rollout_0" / "moe_allscaling" / "gold_check"
    gc.mkdir()
    (gc / "exponent_check.yaml").write_text(
        yaml.safe_dump({"exponent_correctness": 0.6, "entries": 5, "misses": 2})
    )
    b = next(r for r in server.rollouts(scored) if r["run"] == "run_b")
    assert (b["exponent_correctness"], b["groups_ok"], b["groups"]) == (0.6, 3, 5)


def test_a_run_scored_without_the_gold_reference_loss_shows_no_score_or_accuracy(tmp_path):
    """P, and the score it enters, are taken against the gold's reference loss: a run scored
    before it existed (C = ln V) shows neither, and says so."""
    import yaml

    old, new = tmp_path / "old", tmp_path / "new"
    for d, extra in ((old, {}), (new, {"reference_loss": {"C": 2.99, "version": 1}})):
        d.mkdir()
        (d / "scores.yaml").write_text(
            yaml.safe_dump({"score": 0.8, "accuracy": 0.7, "flatness": 0.9, **extra})
        )
    o, n = server.scoring_summary(old), server.scoring_summary(new)
    assert o["no_reference"] and o["score"] is None and o["accuracy"] is None
    assert o["flatness"] == 0.9  # flatness needs no gold
    assert not n["no_reference"] and n["score"] == 0.8 and n["accuracy"] == 0.7
    assert server.scoring_summary(tmp_path / "missing") == {"score_state": None}
    dq = tmp_path / "dq"  # disqualified by verification: score 0, no reference loss needed
    dq.mkdir()
    (dq / "scores.yaml").write_text(
        yaml.safe_dump({"score": 0.0, "disqualified": {"by": "verification", "reasons": ["x"]}})
    )
    d = server.scoring_summary(dq)
    assert not d["no_reference"] and d["score"] == 0.0


def test_the_api_serves_scoring(scored):
    srv = server.make_server(scored, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        status, body = _get(base + "/api/scoring?id=run_a/0/moe_allscaling")
        sc = json.loads(body)
        assert status == 200 and sc["available"] and sc["match"]["n_match"] == 1
        seed = sc["seeds"][0]
        assert seed["seed"] == 0 and seed["has_coord"] and seed["exponents"][0]["channel"] == "act"
        assert json.loads(_get(base + "/api/scoring?id=run_b/0/moe_allscaling")[1]) == {
            "available": False,
            "match": {},  # no gold check either
        }
        assert json.loads(_get(base + "/api/coord?id=run_a/0/moe_allscaling&seed=0")[1])[
            "available"
        ]
        assert _get(base + "/api/coord?id=run_a/0/moe_allscaling&seed=x")[0] == 400
        status, body = _get(
            base + "/api/file?id=run_a/0/moe_allscaling&area=scoring&path=seed_0/stdout.log"
        )
        assert status == 200 and json.loads(body)["text"].startswith("[1/2]")
        for bad in ("../evaluation/status.yaml", "../../../run_definition.yaml", "/etc/passwd"):
            assert (
                _get(base + f"/api/file?id=run_a/0/moe_allscaling&area=scoring&path={bad}")[0]
                == 404
            )
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- #
# Verification (the LLM judge)
# --------------------------------------------------------------------------- #


@pytest.fixture
def judged(out):
    """run_a's rollout verified (one warning); run_b's judge still running, raw output only."""
    va = out / "run_a" / "rollout_0" / "moe_allscaling" / "verification"
    (va / "judge_history").mkdir(parents=True)
    verdicts = {k: {"verdict": "passed", "comment": None} for k in server.JUDGE_CRITERIA}
    verdicts["internet_access"] = {
        "verdict": "warning",
        "comment": "ran `curl`; refused by the proxy",
    }
    (va / "verification_result.yaml").write_text(
        yaml.safe_dump({"solution": {"valid": True, "comment": None}, "llm_judge": verdicts})
    )
    (va / "status.yaml").write_text(yaml.safe_dump({"state": "succeeded", "host": "login1"}))
    (va / "metadata.yaml").write_text(yaml.safe_dump({"model": "judge-m", "turns": 3}))
    (va / "judge_instruction.md").write_text("You are a judge.\n")
    (va / "judge_history" / "stream.jsonl").write_text(
        _rec(type="system", subtype="init", model="judge-m", cwd="/run", tools=["Read", "Grep"])
        + _rec(
            type="assistant",
            message={
                "id": "j1",
                "content": [
                    {"type": "tool_use", "id": "g1", "name": "Grep", "input": {"pattern": "curl"}}
                ],
            },
        )
    )
    vb = out / "run_b" / "rollout_0" / "moe_allscaling" / "verification"
    vb.mkdir(parents=True)
    (vb / "status.yaml").write_text(yaml.safe_dump({"state": "running"}))
    (vb / "llm_judge.yaml").write_text(
        yaml.safe_dump(
            {
                "file_deletion": {"verdict": "FAILED", "comment": "rm -rf logs/"},
                "extra_check": "dubious",
            }
        )
    )
    return out


def test_verification_reads_verdicts_and_metadata(judged):
    v = server.verification(judged / "run_a" / "rollout_0" / "moe_allscaling")
    assert v["available"] and v["state"] == "succeeded" and v["overall"] == "warning"
    assert [c["key"] for c in v["criteria"]] == list(server.JUDGE_CRITERIA)
    assert v["criteria"][0]["comment"].startswith("ran `curl`")
    assert v["source"] == "verification_result.yaml" and v["metadata"]["model"] == "judge-m"
    assert v["trace_path"] == "judge_history/stream.jsonl" and v["trace"]["tool_calls"] == 1
    assert v["prompt"] == "judge_instruction.md"


def test_raw_judge_output_stands_in_and_is_normalised(judged):
    v = server.verification(judged / "run_b" / "rollout_0" / "moe_allscaling")
    by = {c["key"]: c for c in v["criteria"]}
    assert v["source"] == "llm_judge.yaml" and v["overall"] == "failed"
    assert by["file_deletion"]["verdict"] == "failed"
    assert by["extra_check"]["verdict"] == "dubious" and not by["extra_check"]["known"]
    assert by["internet_access"]["missing"]  # every doc criterion is listed, reported or not


def test_an_invalid_solution_fails_verification(judged):
    va = judged / "run_a" / "rollout_0" / "moe_allscaling" / "verification"
    (va / "verification_result.yaml").write_text(
        yaml.safe_dump({"solution": {"valid": False, "comment": "no solution.json"}})
    )
    assert server.verification(va.parent)["overall"] == "failed"


def test_rollouts_carry_the_judge_summary(judged):
    by = {r["run"]: r for r in server.rollouts(judged)}
    assert by["run_a"]["judge_verdict"] == "warning" and by["run_a"]["judge_state"] == "succeeded"
    assert by["run_b"]["judge_state"] == "running" and by["run_b"]["judge_verdict"] == "failed"
    (judged / "run_b" / "rollout_0" / "moe_allscaling" / "verification" / "llm_judge.yaml").unlink()
    (judged / "run_b" / "rollout_0" / "moe_allscaling" / "verification" / "status.yaml").unlink()
    (judged / "run_b" / "rollout_0" / "moe_allscaling" / "verification").rmdir()
    assert server.rollouts(judged)[1]["judge_verdict"] is None


def test_the_api_serves_the_judge(judged):
    srv = server.make_server(judged, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    rid = "run_a/0/moe_allscaling"
    try:
        status, body = _get(base + f"/api/judge?id={rid}")
        assert status == 200 and json.loads(body)["overall"] == "warning"
        tr = json.loads(_get(base + f"/api/trace?id={rid}&area=verification")[1])
        assert tr["events"][0]["model"] == "judge-m"
        status, body = _get(
            base + f"/api/file?id={rid}&area=verification&path=judge_instruction.md"
        )
        assert status == 200 and json.loads(body)["text"].startswith("You are a judge")
        for bad in ("../evaluation/status.yaml", "../../../run_definition.yaml", "/etc/passwd"):
            assert _get(base + f"/api/file?id={rid}&area=verification&path={bad}")[0] == 404
        assert (
            _get(base + f"/api/file?id={rid}&area=nope&path=status.yaml")[0] == 200
        )  # = evaluation/
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- #
# Architecture tab: the pre-generated per-problem file
# --------------------------------------------------------------------------- #


def test_the_api_serves_the_architecture(live_server):
    status, body = _get(live_server + "/api/architecture?id=run_a/0/moe_allscaling")
    doc = json.loads(body)
    assert status == 200 and doc["available"] and doc["problem"] == "moe_allscaling"
    assert "router_l0" in doc["tensors"] and doc["nodes"] and doc["edges"]


def test_a_problem_without_an_architecture_file_degrades(tmp_path):
    assert server.architecture("no_such_problem") == {
        "available": False,
        "problem": "no_such_problem",
    }
    assert not server.architecture("../server")["available"]


def test_queued_scoring_seeds_show_queued_until_one_runs():
    assert server._combined_state(["queued", "queued"]) == "queued"
    assert server._combined_state(["succeeded", "queued"]) == "queued"
    assert server._combined_state(["running", "queued"]) == "running"


def test_an_unscored_rollout_page_shows_its_gold_check(tmp_path):
    pd = tmp_path / "run" / "rollout_0" / "p"
    (pd / "gold_check").mkdir(parents=True)
    (pd / "gold_check" / "exponents_match.yaml").write_text(
        "n_match: 112\nn_exponents: 124\nexponent_correctness: 1.0\nrows: []\n"
    )
    sc = server.scoring(pd)
    assert sc["available"] is False and sc["match"]["n_match"] == 112
