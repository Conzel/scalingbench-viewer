"""The shipped architecture files (src/visualization/architecture/<problem>.json) are exactly
what build_architecture.py derives from the models today. A failure here means a model or
config changed without regenerating them:

    .venv/bin/python src/visualization/build_architecture.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_architecture as ba  # noqa: E402

PROBLEMS = ba.all_problems()


def test_every_problem_has_a_file():
    shipped = sorted(p.stem for p in ba.OUT_DIR.glob("*.json"))
    assert shipped == PROBLEMS


@pytest.mark.parametrize("problem", PROBLEMS)
def test_the_shipped_file_is_current(problem):
    path = ba.OUT_DIR / f"{problem}.json"
    assert path.is_file(), f"missing {path}; run build_architecture.py"
    assert path.read_text() == ba.render(problem), (
        f"{path.name} is stale: regenerate with .venv/bin/python src/visualization/build_architecture.py"
    )


@pytest.mark.parametrize("problem", PROBLEMS)
def test_the_file_covers_every_graded_tensor_and_is_consistent(problem):
    doc = json.loads((ba.OUT_DIR / f"{problem}.json").read_text())
    cfg = json.loads((ba.PROBLEMS / problem / "config.json").read_text())
    graded = {k for k in cfg["tensors"] if not k.startswith("_")}
    assert set(doc["tensors"]) == graded
    ids = {n["id"] for n in doc["nodes"]}
    assert ids == set(range(len(doc["nodes"])))
    assert all(a in ids and b in ids for a, b in doc["edges"])
    # every graded tensor appears in the traced forward (a tensor that never ran would be a bug)
    seen = {n["tensor"] for n in doc["nodes"] if n["kind"] == "tensor"}
    assert seen == graded
    for t in doc["tensors"].values():
        assert len(t["dims"]) == len(t["shape"])
        assert [d["base"] for d in t["dims"]] == t["shape"]
