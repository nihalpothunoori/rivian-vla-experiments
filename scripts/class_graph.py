"""Class-level runtime graph of the quantized pi0.5: which module classes run, nested where,
and which feeds which -- recorded from one real inference with forward hooks on every module.

Only nn.Module calls are hooked (no tensor ops, no function patches). Repeated blocks are
collapsed to one representative: the first SigLIP encoder layer, the first VLM decoder layer on
the prefix pass, the first action-expert decoder layer on denoise step 0, and the top-level flow
with one Euler step. Edges are real tensor hand-offs: a module's input storage matched to an
earlier sibling's output storage. Dashed edges mean "next in execution order, but the tensor was
produced by something that is not a module" -- that is where the function patches (integer
residual add, integer RoPE, integer attention core) and casts sit.

    .venv/bin/python scripts/class_graph.py --model strict
"""

from __future__ import annotations

import argparse
import collections
import logging
import os
import pathlib
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT.parent / ".tools"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
os.environ["PATH"] = f"{TOOLS / 'graphviz' / 'bin'}:{os.environ.get('PATH', '')}"

import torch  # noqa: E402
from torch import nn  # noqa: E402

LOG = logging.getLogger("class_graph")

INT_PREFIXES = ("BridgedInt", "Int")
FLOAT_GENERATORS = {"GemmaRotaryEmbedding"}  # float cos/sin table generator (LUT on device)


_KEEP: list = []  # references to every recorded tensor: the caching allocator must not reuse them


def _keys(x, out: set, depth: int = 0) -> set:
    if depth > 3:
        return out
    if isinstance(x, torch.Tensor):
        try:
            out.add((x.untyped_storage().data_ptr(), x.numel()))
            _KEEP.append(x)
        except Exception:  # noqa: BLE001
            pass
    elif isinstance(x, (list, tuple)):
        for v in x:
            _keys(v, out, depth + 1)
    elif isinstance(x, dict):
        for v in x.values():
            _keys(v, out, depth + 1)
    return out


class Recorder:
    def __init__(self, model: nn.Module):
        self.events: list[dict] = []
        self.stack: list[int] = []
        self.handles = []
        for name, mod in model.named_modules():
            if not name:
                continue
            self.handles.append(mod.register_forward_pre_hook(self._pre(name), with_kwargs=True))
            self.handles.append(mod.register_forward_hook(self._post, with_kwargs=True))

    def _pre(self, name):
        def pre(mod, args, kwargs):
            ev = {"id": len(self.events), "cls": type(mod).__name__, "name": name,
                  "parent": self.stack[-1] if self.stack else None,
                  "in": _keys([args, kwargs], set()), "out": set(), "children": []}
            if self.stack:
                self.events[self.stack[-1]]["children"].append(ev["id"])
            self.events.append(ev)
            self.stack.append(ev["id"])
        return pre

    def _post(self, mod, args, kwargs, out):
        ev = self.events[self.stack.pop()]
        ev["out"] = _keys(out, set())

    def detach(self):
        for h in self.handles:
            h.remove()


# ----------------------------------------------------------------------------- graph building

class Dot:
    def __init__(self):
        self.lines: list[str] = []
        self.n = 0
        self.edges: list[str] = []

    def node_id(self) -> str:
        self.n += 1
        return f"n{self.n}"

    def color(self, cls: str) -> str:
        if cls.startswith(INT_PREFIXES):
            return 'fillcolor="#E1F5EE" color="#0F6E56" fontcolor="#04342C"'  # teal: integer module
        if cls in FLOAT_GENERATORS:
            return 'fillcolor="#FAECE7" color="#993C1D" fontcolor="#4A1B0C"'  # coral: float constant generator
        return 'fillcolor="#F1EFE8" color="#5F5E5A" fontcolor="#2C2C2A"'  # gray: original container


def short(name: str) -> str:
    return name.rsplit(".", 1)[-1] if name else ""


def collapse(children: list[dict]) -> list[tuple[dict, int]]:
    """Merge consecutive siblings with the same (cls, short name) into (event, count)."""
    out: list[tuple[dict, int]] = []
    for ev in children:
        if out and (out[-1][0]["cls"], short(out[-1][0]["name"])) == (ev["cls"], short(ev["name"])):
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((ev, 1))
    return out


def emit_scope(dot: Dot, events: list[dict], children: list[dict], scope_in: set, cluster_label: str | None,
               depth: int, max_depth: int, extra_label: dict | None = None) -> tuple[str, str]:
    """Emit one scope's children in order with hand-off edges. Returns (first_node, last_node)."""
    extra_label = extra_label or {}
    ind = "  " * (depth + 1)
    cid = dot.node_id()
    if cluster_label is not None:
        dot.lines.append(f'{ind}subgraph cluster_{cid} {{ label="{cluster_label}"; style="rounded,dashed"; color="#888780"; fontsize=12;')
    produced: list[tuple[set, str, str]] = []  # (out keys, dot node to attach from, ltail attr)
    node_of: dict[int, str] = {}
    entry_of: dict[int, str] = {}
    first = last = None
    port = None
    if cluster_label is None and depth > 0 and scope_in:
        port = dot.node_id()
        dot.lines.append(f'{ind}{port} [label="in" shape=circle width=0.25 fixedsize=true style=filled fillcolor="#D3D1C7" color="#5F5E5A" fontsize=9];')
    for ev, count in collapse(children):
        label = ev["cls"]
        sub = short(ev["name"])
        if sub and sub != ev["cls"] and not sub.isdigit():
            label += f"\\n{sub}"
        if count > 1:
            label += f"  ×{count}"
        if ev["id"] in extra_label:
            label += f"\\n{extra_label[ev['id']]}"
        nid = dot.node_id()
        kids = [events[c] for c in ev["children"]]
        if kids and depth < max_depth:
            dot.lines.append(f'{ind}subgraph cluster_{nid} {{ label="{label}"; style="rounded"; {dot.color(ev["cls"])} fontsize=12; bgcolor="#F7F7F4";')
            f, l = emit_scope(dot, events, kids, ev["in"], None, depth + 1, max_depth)
            dot.lines.append(f"{ind}}}")
            entry, exit_ = f, l
            attach_in = f' lhead="cluster_{nid}"'
            attach_out = f' ltail="cluster_{nid}"'
        else:
            dot.lines.append(f'{ind}{nid} [label="{label}" shape=box style="rounded,filled" {dot.color(ev["cls"])} fontsize=11];')
            entry = exit_ = nid
            attach_in = attach_out = ""
        # edges from producers of this event's inputs
        got = False
        for keys, src, src_attach in reversed(produced):
            if ev["in"] & keys:
                dot.edges.append(f'{src} -> {entry} [{src_attach.strip()}{attach_in} color="#5F5E5A"];')
                got = True
        if port is not None and ev["in"] & scope_in:
            dot.edges.append(f'{port} -> {entry} [color="#5F5E5A"{attach_in}];')
            got = True
        if not got and first is not None:
            dot.edges.append(f'{last} -> {entry} [style=dashed color="#888780"{attach_in}];')
        produced.append((ev["out"], exit_, attach_out))
        node_of[ev["id"]] = exit_
        entry_of[ev["id"]] = entry
        if first is None:
            first = port or entry
        last = exit_
    if cluster_label is not None:
        dot.lines.append(f"{ind}}}")
    return first or "", last or ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="strict", choices=("strict", "hybrid", "hybrid_v2"))
    ap.add_argument("--out-dir", type=pathlib.Path)
    ap.add_argument("--num-steps", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)

    import model_check
    from int16_graph_trace import redirect_forward_through_call
    from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to

    out_dir = a.out_dir or REPO_ROOT / "outputs" / "int16_graph_trace" / a.model
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    t0 = time.time()
    _, model, _ = model_check.build(a.model, device)
    LOG.info("built %s in %.0fs", a.model, time.time() - t0)
    model.eval()
    pwe = model.paligemma_with_expert
    for m in (pwe, pwe.paligemma.language_model, pwe.gemma_expert.model):
        redirect_forward_through_call(m)

    obs = obs_to(load_calib(1)[0], device)
    torch.manual_seed(0)
    noise = torch.randn(1, model.config.action_horizon, model.config.action_dim, device=device)
    rec = Recorder(model)
    with torch.no_grad():
        model.sample_actions(device, obs, noise=noise, num_steps=a.num_steps)
    rec.detach()
    events = rec.events
    LOG.info("%d module calls recorded", len(events))

    roots = [e for e in events if e["parent"] is None]
    by_cls = collections.Counter(e["cls"] for e in events)
    LOG.info("top-level calls: %s", [(e["cls"], short(e["name"])) for e in roots][:24])

    def first_where(pred):
        return next(e for e in events if pred(e))

    siglip_layer = first_where(lambda e: e["cls"] == "SiglipEncoderLayer")
    vlm_layer = first_where(lambda e: e["cls"] == "GemmaDecoderLayer" and "language_model" in e["name"])
    exp_layer = first_where(lambda e: e["cls"] == "GemmaDecoderLayer" and "gemma_expert" in e["name"])

    # top level: prefix part (everything before the first time_mlp_in) + one denoise step
    step_starts = [i for i, e in enumerate(roots) if short(e["name"]) == "action_in_proj"]
    prefix_part = roots[: step_starts[0]] if step_starts else roots
    one_step = roots[step_starts[0]: step_starts[1]] if len(step_starts) > 1 else roots[step_starts[0]:]

    dot = Dot()
    dot.lines.append('digraph G { compound=true; rankdir=TB; nodesep=0.25; ranksep=0.35; fontname="Helvetica"; node [fontname="Helvetica"]; edge [fontname="Helvetica" arrowsize=0.7];')
    dot.lines.append(f'label="{a.model} int16 graph: module classes recorded from one inference (forward hooks only).\\nteal = integer module, gray = original container, coral = float constant generator. dashed = hand-off through a non-module op (patched residual / RoPE / attention, casts)."; labelloc=t; fontsize=13;')

    # Top-level flow. Depth 1 inside so GemmaModel shows as a box of layers (collapsed).
    dot.lines.append('  subgraph cluster_top { label="PI0Pytorch.sample_actions (int_sample_actions): prefix pass, then one of 8 Euler steps"; style="rounded,dashed"; color="#888780"; fontsize=12;')
    f1, l1 = emit_scope(dot, events, prefix_part, set(), "prefix: embed_prefix → VLM pass (KV cache)", 1, 2)
    f2, l2 = emit_scope(dot, events, one_step, set(), "one denoise step (×8): embed_suffix → expert pass → velocity → IntFlowEuler", 1, 2)
    dot.edges.append(f'{l1} -> {f2} [style=dashed color="#888780" label="KV cache"];')
    dot.lines.append("  }")

    for label, ev in (("one SiglipEncoderLayer (×27 per camera, ×3 cameras)", siglip_layer),
                      ("one VLM GemmaDecoderLayer, prefix pass (×18)", vlm_layer),
                      ("one action-expert GemmaDecoderLayer, denoise step (×18 per step)", exp_layer)):
        kids = [events[c] for c in ev["children"]]
        emit_scope(dot, events, kids, ev["in"], label, 0, 3)

    dot.lines.extend("  " + e for e in dot.edges)
    dot.lines.append("}")
    gv = out_dir / "class_graph.gv"
    gv.write_text("\n".join(dot.lines))
    for fmt in ("svg", "png"):
        subprocess.run(["dot", f"-T{fmt}", "-o", str(out_dir / f"class_graph.{fmt}"), str(gv)], check=True, timeout=600)
    LOG.info("wrote %s (.gv/.svg/.png); classes seen: %s", out_dir / "class_graph", dict(by_cls))


if __name__ == "__main__":
    main()
