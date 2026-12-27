#!/usr/bin/env python3
"""Generate ``src/visualization/architecture/<problem>.json`` for the viewer's Architecture tab.

    ../scalingbench/.venv/bin/python src/visualization/build_architecture.py            # regenerate every problem
    ../scalingbench/.venv/bin/python src/visualization/build_architecture.py gdn_adamw  # just one
    ../scalingbench/.venv/bin/python src/visualization/build_architecture.py --check    # exit 1 if a file is stale

The viewer has no torch, so the architecture is derived here, from the ground truth, and
shipped as one file per problem inside the viewer's own folder, which deploy/viewer/deploy.sh
already copies into the image (a problem folder must hold only its contract files). Run it
after changing a ``problems/<p>/model.py``, ``config.json`` or ``src/scaled_model_factory.py``;
``src/visualization/tests/test_architecture.py`` fails while a committed file is stale.

How it is derived, per problem (nothing is written by hand):

* The problem's workspace is generated and imported exactly as the harness does
  (``src/build_workspace.import_workspace``), and the model is built on torch's ``meta``
  device: shapes only, no memory, no numbers. Graded tensors are the model's
  ``ScaledModule``s; their names are checked against the config's ``tensors`` block.
* Shapes at the base point, at every ladder rung, and with each scale axis doubled alone
  give each dimension's size and which axes it scales with (and how fast).
* One forward of the meta model on a meta-device probe batch (the shape of the problem's
  own probe batch) is traced. Module hooks see every graded tensor's call; a
  ``TorchFunctionMode`` follows which call's output reaches which input (the dataflow);
  helper functions of the model file become single nodes (``_rms_norm``,
  ``gated_delta_rule``, ...); ``publish_activation`` / ``publish_channel`` calls become
  probe nodes. Nothing is computed: meta tensors have no data.
* Coord-check channels per tensor are the module's own ``channels`` / ``bwd_channels``
  after construction (so they include the expert aggregation channels where the model adds
  them).

The role of each tensor ("attention in-projection", "router", ...) and its muP class
(input / hidden / output / vector) are DERIVED from the above (module class, which dims
scale, position in the traced graph, the enclosing method or submodule) and are labelled as
such in the viewer.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import json
import math
import os
import sys
import textwrap
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
#: the viewer's own repository
VIEWER = HERE.parents[1]
#: a scalingbench checkout, for the shipped problems: $SCALINGBENCH_REPO, else ../scalingbench
#: beside this repository (the viewer lives apart so its changes never move scalingbench's main)
REPO = Path(os.environ.get("SCALINGBENCH_REPO") or VIEWER.parent / "scalingbench").resolve()
PROBLEMS = REPO / "problems"
OUT_DIR = HERE / "architecture"
SCHEMA = 1

#: torch functions that become a node of their own even with a single input (named by the op)
NOTABLE_OPS = {
    "gelu", "silu", "relu", "sigmoid", "softplus", "softmax", "log_softmax", "tanh", "exp",
    "scaled_dot_product_attention", "topk", "normalize", "cross_entropy", "conv1d",
    "layer_norm", "rms_norm", "embedding",
}  # fmt: skip
#: binary ops: a node only where they merge two different branches
_OP_ALIASES = {
    "__add__": "add", "__radd__": "add", "__iadd__": "add", "add_": "add",
    "__mul__": "mul", "__rmul__": "mul", "__imul__": "mul", "mul_": "mul",
    "__sub__": "sub", "__rsub__": "sub", "__isub__": "sub", "sub_": "sub",
    "__truediv__": "div", "__rtruediv__": "div", "div_": "div",
    "__matmul__": "matmul", "__rmatmul__": "matmul", "__setitem__": "setitem",
}  # fmt: skip
#: workspace functions that are plumbing, never nodes
_NOT_NODES = {"build_model", "publish_channel", "publish_activation", "record_routing", "problem",
              "routing_summary", "rms", "_rms_parts", "vocab_size"}  # fmt: skip
#: module-class families, most specific first: (class name, dims, fan_in index, fan_out index)
_KINDS = [
    ("ScaledExpertLinear", ["experts", "in", "out"], 1, 2),
    ("ScaledEmbedding", ["vocab", "embedding"], None, 1),
    ("ScaledDepthwiseConv1d", ["channels", "taps"], 1, None),
    ("ScaledGain", None, None, None),
    ("ScaledBias", None, None, None),
    ("ScaledLinear", ["out", "in"], 1, 0),
]


# --------------------------------------------------------------------------- #
# Workspace and model construction
# --------------------------------------------------------------------------- #


def _workspace(problem: str):
    sys.path.insert(0, str(REPO / "src"))
    from build_workspace import import_workspace

    return import_workspace(problem)


def _fix_vocab(ws) -> None:
    """Size the vocabulary from the dataset's declared constant: the corpus is not needed
    to know its vocabulary, and a fineweb problem must not fall back to a synthetic one."""
    orig = ws.model.vocab_size

    def vocab(cfg, _orig=orig, _data=ws.data):
        name = cfg.data.get("dataset")
        if name == "fineweb":
            return int(_data.FINEWEB_VOCAB)
        if name == "dolma":
            return int(_data.DOLMA_VOCAB)
        return _orig(cfg)

    ws.model.vocab_size = vocab
    # a problem file may have imported it into the model module under the same name only
    for mod in (ws.model,):
        if getattr(mod, "vocab_size", None) is orig:
            mod.vocab_size = vocab


def _build(ws, cfg, point):
    import torch

    return ws.problem.build_model(cfg, point, torch.device("meta"))


def _point(ws, cfg, values: Dict[str, int]):
    return type(cfg.base_point)(dict(values))


def _probe_batch(ws, cfg):
    """A meta-device batch shaped like the problem's own probe batch (two sequences)."""
    import torch

    data = {**cfg.data, "dataset": "synthetic", "val_batch_size": 0, "probe_batch_size": 2}
    scfg = dataclasses.replace(cfg, data=data)
    build = getattr(ws.problem, "build_data", None) or ws.data.build_data
    src = build(scfg, cfg.base_point, 0, torch.device("cpu"))
    batch = src.probe_batch() if hasattr(src, "probe_batch") else src.probe
    if torch.is_tensor(batch):
        batch = (batch,)
    return tuple(
        torch.empty(t.shape, dtype=t.dtype, device="meta") if torch.is_tensor(t) else t
        for t in batch
    )


def _batch_names(model, n: int) -> List[str]:
    """The names forward() unpacks its batch into (``ids, targets = batch``)."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(type(model).forward)))
    except (OSError, TypeError, SyntaxError):
        return [f"batch[{i}]" for i in range(n)]
    fn = tree.body[0]
    arg = fn.args.args[1].arg if len(fn.args.args) > 1 else "batch"
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Name)
            and node.value.id == arg
            and isinstance(node.targets[0], ast.Tuple)
        ):
            names = [e.id if isinstance(e, ast.Name) else "_" for e in node.targets[0].elts]
            if len(names) == n:
                return names
    return [f"batch[{i}]" for i in range(n)]


# --------------------------------------------------------------------------- #
# Dataflow tracing on meta tensors
# --------------------------------------------------------------------------- #


class _Tracer:
    """Follows, for every live tensor, the set of nodes it was last computed from."""

    def __init__(self, model, scaled: Dict[str, Any]):
        from torch.utils.weak import WeakTensorKeyDictionary

        self.model = model
        self.frontier = WeakTensorKeyDictionary()
        self.nodes: List[Dict[str, Any]] = []
        self.edges: Set[Tuple[int, int]] = set()
        self.alias: Dict[int, int] = {}
        self.scope: List[str] = []
        self.suppress = 0
        self.param_owner = {id(m.weight): name for name, m in scaled.items()}
        self.direct_nodes: Dict[str, int] = {}
        self.published: Dict[str, List[str]] = {}
        self.next_id = 0  # ids are never reused, so a collapsed node's alias cannot loop

    # -- nodes and frontiers -------------------------------------------------- #

    def node(self, kind: str, label: str, inputs: Set[int], **extra) -> int:
        nid = self.next_id
        self.next_id += 1
        self.nodes.append(
            {"id": nid, "kind": kind, "label": label, "scope": list(self.scope), **extra}
        )
        for src in inputs:
            self.edges.add((src, nid))
        return nid

    def resolve(self, nid: int) -> int:
        while nid in self.alias:
            nid = self.alias[nid]
        return nid

    def get(self, t) -> Set[int]:
        import torch

        if not isinstance(t, torch.Tensor):
            return set()
        if isinstance(t, torch.nn.Parameter) and id(t) in self.param_owner:
            name = self.param_owner[id(t)]
            if name not in self.direct_nodes:  # a weight used directly, not through its module
                self.direct_nodes[name] = self.node("tensor", name, set(), tensor=name, direct=True)
            return {self.direct_nodes[name]}
        return {self.resolve(n) for n in self.frontier.get(t, ())}

    def set(self, t, fr: Set[int]) -> None:
        import torch

        if isinstance(t, torch.Tensor) and not isinstance(t, torch.nn.Parameter):
            self.frontier[t] = frozenset(fr)

    @staticmethod
    def tensors(obj) -> List[Any]:
        import torch
        from torch.utils._pytree import tree_flatten

        return [x for x in tree_flatten(obj)[0] if isinstance(x, torch.Tensor)]

    def frontier_of(self, obj) -> Set[int]:
        out: Set[int] = set()
        for t in self.tensors(obj):
            out |= self.get(t)
        return out

    # -- torch ops -------------------------------------------------------------- #

    def on_op(self, func, args, kwargs, out) -> None:
        name = getattr(func, "__name__", str(func))
        ins = self.tensors((args, kwargs))
        frs = [self.get(t) for t in ins]
        union = set().union(*frs) if frs else set()
        outs = self.tensors(out)
        inplace = (
            name.endswith("_")
            and not name.startswith("__")
            or name.startswith("__i")
            or name == "__setitem__"
        )
        if inplace and ins:
            outs = outs + [ins[0]]
        if not outs or not union:
            return
        op = _OP_ALIASES.get(name, name.strip("_"))
        nonempty = [f for f in frs if f]
        merges = len({frozenset(f) for f in nonempty}) > 1 and not any(f >= union for f in nonempty)
        if op in NOTABLE_OPS or merges:
            fr = {self.node("op", op, union)}
        else:
            fr = union
        for t in outs:
            self.set(t, fr)


def _install(tracer: _Tracer, ws, model):
    """Hooks, wrappers and patches that feed the tracer; returns an undo function."""
    import torch.nn as nn
    from torch.overrides import TorchFunctionMode

    mm = ws.model
    scaled_cls = mm.ScaledModule
    undo = []

    class Mode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            if not tracer.suppress:
                tracer.on_op(func, args, kwargs, out)
            return out

    # graded tensors: one node per call, nothing traced inside
    def pre_scaled(mod, args):
        mod._arch_in = tracer.frontier_of(args) if not tracer.suppress else None
        tracer.suppress += 1

    def post_scaled(mod, args, out):
        tracer.suppress -= 1
        if mod._arch_in is None:
            return
        nid = tracer.node("tensor", mod.sb_name, mod._arch_in, tensor=mod.sb_name)
        for t in tracer.tensors(out):
            tracer.set(t, {nid})

    # submodules and their private methods: scopes
    def pre_scope(mod, args):
        tracer.scope.append(mod._arch_path)

    def post_scope(mod, args, out):
        tracer.scope.pop()

    names = {m: n for n, m in model.named_modules()}
    for mod, path in names.items():
        if isinstance(mod, scaled_cls):
            undo.append(mod.register_forward_pre_hook(pre_scaled).remove)
            undo.append(mod.register_forward_hook(post_scaled).remove)
            continue
        if mod is model or isinstance(mod, (nn.ModuleList, nn.ModuleDict, nn.Sequential)):
            continue
        mod._arch_path = path
        undo.append(mod.register_forward_pre_hook(pre_scope).remove)
        undo.append(mod.register_forward_hook(post_scope).remove)
        for klass in type(mod).__mro__:
            if klass.__module__.startswith("torch"):
                break
            for meth, fn in vars(klass).items():
                if (
                    inspect.isfunction(fn)
                    and meth.startswith("_")
                    and not meth.startswith("__")
                    and meth not in vars(mod)
                ):
                    setattr(mod, meth, _scoped_method(tracer, getattr(mod, meth), f"{path}.{meth}"))

    # helper functions of the model file: one node each
    for fname, fn in list(vars(mm).items()):
        if (
            inspect.isfunction(fn)
            and fn.__module__ == mm.__name__
            and fname not in _NOT_NODES
            and not fname.startswith("__")
        ):
            setattr(mm, fname, _collapsing(tracer, fn, fname))
            undo.append(lambda n=fname, f=fn: setattr(mm, n, f))

    # what the model publishes for the coordinate check
    def publish_activation(name, tensor):
        if not tracer.suppress:
            tracer.node("probe", name, tracer.get(tensor), tensor=name, channels=["rms"])

    def publish_channel(name, channel, tensor):
        if tracer.suppress:
            return
        tracer.published.setdefault(name, [])
        if channel not in tracer.published[name]:
            tracer.published[name].append(channel)
        tracer.node(
            "publish", f"{channel} of {name}", tracer.get(tensor), tensor=name, channel=channel
        )

    for fname, fn in (
        ("publish_activation", publish_activation),
        ("publish_channel", publish_channel),
    ):
        if hasattr(mm, fname):
            old = getattr(mm, fname)
            setattr(mm, fname, fn)
            undo.append(lambda n=fname, f=old: setattr(mm, n, f))

    def remove():
        for u in reversed(undo):
            u()

    return Mode(), remove


def _scoped_method(tracer: _Tracer, bound, path: str):
    def wrapper(*args, **kwargs):
        tracer.scope.append(path)
        try:
            return bound(*args, **kwargs)
        finally:
            tracer.scope.pop()

    return wrapper


def _collapsing(tracer: _Tracer, fn, label: str):
    """Run ``fn`` traced; afterwards replace everything it created by one node, unless a
    graded tensor or a probe was among it (then it stays a scope)."""

    def wrapper(*args, **kwargs):
        if tracer.suppress:
            return fn(*args, **kwargs)
        inputs = tracer.frontier_of((args, kwargs))
        first = len(tracer.nodes)
        tracer.scope.append(label)
        try:
            out = fn(*args, **kwargs)
        finally:
            tracer.scope.pop()
        inner = tracer.nodes[first:]
        if any(n["kind"] != "op" for n in inner):
            return out  # contains a graded tensor or probe: keep it expanded
        if not inputs or not tracer.tensors(out):
            return out
        del tracer.nodes[first:]
        dead = {n["id"] for n in inner}
        tracer.edges = {e for e in tracer.edges if e[0] not in dead and e[1] not in dead}
        nid = tracer.node("fn", label, inputs)
        for d in dead:
            tracer.alias[d] = nid  # d < nid: aliases always point forward
        for t in tracer.tensors(out):
            tracer.set(t, {nid})
        return out

    wrapper.__wrapped__ = fn
    return wrapper


# --------------------------------------------------------------------------- #
# Per-tensor facts
# --------------------------------------------------------------------------- #


def _kind(mod) -> Tuple[str, Optional[List[str]], Optional[int], Optional[int]]:
    names = [k.__name__ for k in type(mod).__mro__]
    for cls, dims, fi, fo in _KINDS:
        if cls in names:
            return cls, dims, fi, fo
    return type(mod).__name__, None, None, None


def _shapes(models: Dict[str, Any]) -> Dict[str, Dict[str, List[int]]]:
    return {
        key: {name: list(m.weight.shape) for name, m in model.scaled_modules().items()}
        for key, model in models.items()
    }


def _fmt_exp(e: float) -> str:
    return str(int(e)) if float(e).is_integer() else f"{e:g}"


def _scaling_text(size: int, per_axis: Dict[str, float], base: Dict[str, int]) -> str:
    """``3·N``, ``N/32``, ``M`` ... from the base size and the axis exponents; ``fixed`` if none."""
    if not per_axis:
        return "fixed"
    terms = [a if e == 1 else f"{a}^{_fmt_exp(e)}" for a, e in per_axis.items()]
    denom = math.prod(base[a] ** e for a, e in per_axis.items())
    coef = Fraction(size) / Fraction(denom) if float(denom).is_integer() else None
    body = "·".join(terms)
    if coef is None or coef.numerator > 64 or coef.denominator > 4096:
        return "∝ " + body
    if coef == 1:
        return body
    if coef.denominator == 1:
        return f"{coef.numerator}·{body}"
    if coef.numerator == 1:
        return f"{body}/{coef.denominator}"
    return f"{coef.numerator}·{body}/{coef.denominator}"


def _affine_text(axis: str, slope: Fraction, offset: Fraction) -> str:
    lin = (
        axis
        if slope == 1
        else f"{axis}/{slope.denominator}"
        if slope.numerator == 1
        else f"{slope}·{axis}"
    )
    off = f" + {offset}" if offset > 0 else f" − {-offset}" if offset < 0 else ""
    return lin + off


def _layer_of(path: str, lists: Set[str]) -> Optional[int]:
    parts = path.split(".")
    for i in range(len(parts) - 1):
        if ".".join(parts[: i + 1]) in lists and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


# --------------------------------------------------------------------------- #
# The document
# --------------------------------------------------------------------------- #


def describe(problem: str) -> Dict[str, Any]:
    import torch
    import torch.nn as nn

    ws = _workspace(problem)
    _fix_vocab(ws)
    cfg = ws.problem.cfg
    raw = json.loads((PROBLEMS / problem / "config.json").read_text())
    config_tensors = [k for k in raw.get("tensors", {}) if not k.startswith("_")]
    axes = [a.name for a in cfg.axes]
    base = dict(cfg.base_point.values)
    ladder = [dict(p.values) for p in cfg.ladder()]
    moving = [a for a in axes if len({p[a] for p in ladder}) > 1]

    model = _build(ws, cfg, cfg.base_point)
    scaled = model.scaled_modules()
    missing = sorted(set(config_tensors) - set(scaled))
    extra = sorted(set(scaled) - set(config_tensors))
    if missing or extra:
        raise RuntimeError(
            f"{problem}: config tensors and model disagree: missing {missing}, extra {extra}"
        )

    # sizes: ladder rungs, and each axis doubled alone (which axes a dimension follows)
    rung_models = {i: _build(ws, cfg, _point(ws, cfg, p)) for i, p in enumerate(ladder)}
    rung_shapes = _shapes(rung_models)
    del rung_models
    base_shapes = _shapes({"b": model})["b"]
    axis_exp: Dict[str, Dict[str, List[Optional[float]]]] = {
        n: [{} for _ in s] for n, s in base_shapes.items()
    }
    axis_ok: Dict[str, bool] = {}
    for a in axes:
        try:
            m2 = _build(ws, cfg, _point(ws, cfg, {**base, a: base[a] * 2}))
        except Exception:  # an axis that cannot move alone (a constraint ties it to another)
            axis_ok[a] = False
            continue
        axis_ok[a] = True
        for name, mod in m2.scaled_modules().items():
            for i, (s0, s1) in enumerate(zip(base_shapes[name], mod.weight.shape)):
                axis_exp[name][i][a] = (int(s0), int(s1))
        del m2

    # forward order and dataflow
    batch = _probe_batch(ws, cfg)
    tracer = _Tracer(model, scaled)
    names = _batch_names(model, len(batch))
    inputs = []
    for nm, t in zip(names, batch):
        if torch.is_tensor(t):
            nid = tracer.node(
                "input", nm, set(), shape=list(t.shape), dtype=str(t.dtype).replace("torch.", "")
            )
            tracer.set(t, {nid})
            inputs.append(nid)
    mode, remove = _install(tracer, ws, model)
    model.eval()
    try:
        with torch.no_grad(), mode:
            out = model(batch)
    finally:
        remove()
    outs = tracer.frontier_of(out)
    tracer.node("output", "output", outs)

    lists = {n for n, m in model.named_modules() if isinstance(m, nn.ModuleList)}
    paths = {m.sb_name: n for n, m in model.named_modules() if isinstance(m, ws.model.ScaledModule)}

    # nodes in forward order; layer = the ModuleList entry it ran in
    for n in tracer.nodes:
        n["layer"] = None
        for s in n["scope"]:
            lay = _layer_of(s, lists)
            if lay is not None:
                n["layer"] = lay
                break
        if n["kind"] == "tensor" and n["layer"] is None:
            n["layer"] = _layer_of(paths[n["tensor"]], lists)
    # dense ids in forward order (collapsed helper calls left gaps)
    renum = {n["id"]: i for i, n in enumerate(tracer.nodes)}
    for n in tracer.nodes:
        n["id"] = renum[n["id"]]
    inputs = [renum[i] for i in inputs]
    edges = {(renum[tracer.resolve(a)], renum[tracer.resolve(b)]) for a, b in tracer.edges}
    edges = sorted(e for e in edges if e[0] != e[1])

    published = {}
    for n in tracer.nodes:
        if n["kind"] == "probe":
            published.setdefault(n["label"], n)

    tensors = {}
    order = {}
    for n in tracer.nodes:
        if n["kind"] == "tensor":
            order.setdefault(n["tensor"], n["id"])
    for name in config_tensors:
        mod = scaled[name]
        kind, dim_names, fi, fo = _kind(mod)
        shape = base_shapes[name]
        if dim_names is None or len(dim_names) != len(shape):
            dim_names = ["features"] if len(shape) == 1 else [f"dim {i}" for i in range(len(shape))]
            fi = fo = None
        dims = []
        for i, size in enumerate(shape):
            per, affine = {}, []
            for a, (s0, s1) in axis_exp[name][i].items():
                if s1 == s0:
                    continue
                e = math.log2(s1 / s0)
                if s0 and abs(e * 2 - round(e * 2)) < 1e-9:
                    per[a] = round(e, 3)  # a power of the axis (in steps of 0.5)
                else:  # e.g. N/16 + 16: linear in the axis with an offset
                    per[a] = 1.0
                    slope = Fraction(s1 - s0, base[a])
                    affine.append(_affine_text(a, slope, Fraction(s0) - slope * base[a]))
            dims.append(
                {
                    "name": dim_names[i],
                    "role": "fan_in" if i == fi else "fan_out" if i == fo else None,
                    "base": size,
                    "axes": per,
                    "scaling": " · ".join(affine) if affine else _scaling_text(size, per, base),
                    "ladder": [rung_shapes[r][name][i] for r in range(len(ladder))],
                }
            )
        tensors[name] = {
            "name": name,
            "module": paths[name],
            "module_class": type(mod).__name__,
            "kind": kind,
            "layer": _layer_of(paths[name], lists),
            "shape": shape,
            "dims": dims,
            "fan_in_base": mod.fan_in_base,
            "params_base": int(math.prod(shape)),
            "trainable": bool(getattr(mod.hp, "trainable", True)),
            "channels": list(mod.channels),
            "bwd_channels": list(mod.bwd_channels),
            "publishes": tracer.published.get(name, []),
            "mup_class": _mup_class(kind, dims, fi, fo, moving, mod.fan_in_base),
            "first_node": order.get(name),
        }
    _assign_roles(tracer.nodes, edges, tensors)

    return {
        "schema": SCHEMA,
        "problem": problem,
        "task": raw.get("task"),
        "family": raw.get("family"),
        "optimizer": raw.get("optimizer"),
        "model_class": type(model).__name__,
        "axes": {
            a: {
                "base": base[a],
                "ladder": [p[a] for p in ladder],
                "moves": a in moving,
                "independent": axis_ok.get(a, False),
            }
            for a in axes
        },
        "blocks": sorted(lists),
        # class of every submodule that is not itself a graded tensor (blocks, mixers, MLPs)
        "modules": {
            n: type(m).__name__
            for n, m in model.named_modules()
            if n and not isinstance(m, (ws.model.ScaledModule, nn.ModuleList))
        },
        "n_layers": max((n["layer"] for n in tracer.nodes if n["layer"] is not None), default=-1)
        + 1,
        "inputs": inputs,
        "tensors": tensors,
        "probes": {
            k: {"name": k, "layer": v["layer"], "node": v["id"], "channels": v.get("channels", [])}
            for k, v in published.items()
        },
        "nodes": [_slim(n) for n in tracer.nodes],
        "edges": [list(e) for e in edges],
    }


def _slim(n: Dict[str, Any]) -> Dict[str, Any]:
    keep = {k: v for k, v in n.items() if v not in (None, [], False) or k in ("id", "layer")}
    return keep


def _mup_class(kind, dims, fi, fo, moving, fan_in_base) -> str:
    """input / hidden / output by whether fan-in and fan-out grow along the ladder; vector for
    per-coordinate tensors (gains, biases, depthwise filters: the harness gives them fan_in 1)."""
    if kind == "ScaledEmbedding":
        return "input"
    if len(dims) == 1 or kind in ("ScaledGain", "ScaledBias") or fan_in_base == 1:
        return "vector"
    if kind == "ScaledDepthwiseConv1d":
        return "vector"  # one filter per channel: elementwise over the scaling axis

    def scales(i):
        return i is not None and any(a in moving for a in dims[i]["axes"])

    fin, fout = scales(fi), scales(fo)
    if fi is None and fo is None:
        return "other"
    if kind == "ScaledEmbedding" or (not fin and fout):
        return "input"
    if fin and fout:
        return "hidden"
    if fin and not fout:
        return "output"
    return "fixed"


def _assign_roles(nodes, edges, tensors) -> None:
    """A readable role per tensor, from its module class, its place in the traced graph and
    the method or submodule it ran in. Derived, not declared anywhere: the viewer says so."""
    succ: Dict[int, List[int]] = {}
    pred: Dict[int, List[int]] = {}
    for a, b in edges:
        succ.setdefault(a, []).append(b)
        pred.setdefault(b, []).append(a)
    by_id = {n["id"]: n for n in nodes}
    kind_of = {name: t["kind"] for name, t in tensors.items()}

    def nkind(nid):
        n = by_id[nid]
        return kind_of.get(n.get("tensor")) if n["kind"] == "tensor" else n["kind"]

    def ancestors(nid):
        seen, stack = set(), list(pred.get(nid, []))
        while stack:
            c = stack.pop()
            if c not in seen:
                seen.add(c)
                stack.extend(pred.get(c, []))
        return seen

    def reach(nid, nxt, depth):
        seen, front = set(), [nid]
        for _ in range(depth):
            front = [s for f in front for s in nxt.get(f, []) if s not in seen]
            seen.update(front)
        return seen

    # residual adds, in forward order: h + f(h), where h is the stream so far (the embedding
    # output or an earlier residual add) and also feeds f's input
    stream = {n["id"] for n in nodes if nkind(n["id"]) == "ScaledEmbedding"}
    residual = set()
    for n in nodes:
        if n["kind"] == "op" and n["label"] == "add":
            ps = pred.get(n["id"], [])
            if any(p in stream and p in ancestors(q) for p in ps for q in ps if p != q):
                residual.add(n["id"])
                stream.add(n["id"])
                n["residual"] = True

    readout = None
    out = next((n for n in nodes if n["kind"] == "output"), None)
    if out is not None:
        back = sorted(ancestors(out["id"]), reverse=True)
        readout = next((by_id[c]["tensor"] for c in back if by_id[c]["kind"] == "tensor"), None)

    def reads_stream(nid):
        """Reaches the residual stream going up through norms, gains and ops only."""
        front, seen = [nid], set()
        for _ in range(8):
            nxt = []
            for f in front:
                for p in pred.get(f, []):
                    if p in seen:
                        continue
                    seen.add(p)
                    if p in stream:
                        return True
                    k = nkind(p)
                    if k in ("ScaledGain", "fn", "op", "ScaledBias"):
                        nxt.append(p)
            front = nxt
        return False

    def writes_stream(nid):
        front = [nid]
        for _ in range(3):
            front = [s for f in front for s in succ.get(f, []) if by_id[s]["kind"] == "op"]
            if any(f in residual for f in front):
                return True
        return False

    for name, t in tensors.items():
        nid = t["first_node"]
        node = by_id.get(nid) if nid is not None else None
        scope = (node or {}).get("scope") or []
        inner = scope[-1].split(".")[-1] if scope else ""
        t["scope"] = "" if inner.isdigit() else inner
        kind = t["kind"]
        down = [by_id[d] for d in reach(nid, succ, 6)] if nid is not None else []
        feeds_expert = any(
            d["kind"] == "tensor" and kind_of.get(d.get("tensor")) == "ScaledExpertLinear"
            for d in down
        )
        gates = any(d["kind"] == "publish" and d.get("channel") == "gates" for d in down)
        direct = [by_id[s] for s in succ.get(nid, [])] if nid is not None else []
        if kind == "ScaledEmbedding":
            role = "embedding"
        elif kind == "ScaledGain":
            role = "norm gain"
        elif kind == "ScaledBias":
            role = "bias" if not (node or {}).get("direct") else "parameter (used directly)"
        elif kind == "ScaledDepthwiseConv1d":
            role = "short conv"
        elif kind == "ScaledExpertLinear":
            role = "expert out (aggregated)" if t["publishes"] else "expert in"
        elif name == readout:
            role = "readout"
        elif (
            kind == "ScaledLinear"
            and gates
            and not any(
                d["kind"] == "tensor" and kind_of.get(d.get("tensor")) == "ScaledExpertLinear"
                for d in direct
            )
            and (
                feeds_expert
                or any(
                    d["kind"] == "op" and d["label"] in ("topk", "sigmoid", "softmax")
                    for d in direct
                )
            )
        ):
            role = "router"
        elif (
            kind == "ScaledLinear" and stream and nid is not None and not (ancestors(nid) & stream)
        ):
            role = "conditioning projection"  # computed off the residual stream (e.g. a timestep MLP, adaLN)
        elif kind == "ScaledLinear":
            r, w = reads_stream(nid), writes_stream(nid)
            role = (
                "in-projection"
                if r and not w
                else "out-projection"
                if w and not r
                else "projection"
            )
        else:
            role = (
                f"elementwise weight ({t['module_class']})"
                if t["fan_in_base"] == 1
                else t["module_class"]
            )
        t["role"] = role


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def all_problems() -> List[str]:
    return sorted(
        p.parent.name for p in PROBLEMS.glob("*/config.json") if (p.parent / "model.py").exists()
    )


def render(problem: str) -> str:
    return json.dumps(describe(problem), indent=1, ensure_ascii=False) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("problems", nargs="*", help="default: every problem in problems/")
    ap.add_argument(
        "--check", action="store_true", help="only compare; exit 1 if any file is stale"
    )
    args = ap.parse_args(argv)
    stale = []
    for p in args.problems or all_problems():
        text = render(p)
        path = OUT_DIR / f"{p}.json"
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(p)
            continue
        if not path.is_file() or path.read_text() != text:
            OUT_DIR.mkdir(exist_ok=True)
            path.write_text(text)
            print(f"wrote {path.relative_to(VIEWER)}")
        else:
            print(f"unchanged {path.relative_to(VIEWER)}")
    if stale:
        print(
            "stale: "
            + ", ".join(stale)
            + f"\nregenerate: ../scalingbench/.venv/bin/python {Path(__file__).relative_to(VIEWER)}"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
