"""Runtime trace of the strict-int16 graph: what actually runs during one inference.

Builds the strict model exactly as ``serve_int_sim_policy`` does, runs ONE real
``sample_actions`` on a calibration observation, and records four things:

1. MODULE CENSUS (forward hooks on every module): call count, input/output dtypes.
   A swapped module that is never called is dead weight; a module class that is
   called but is not a ``BridgedInt*``/``Int*`` class is float compute.

2. OP CENSUS (``torch.overrides.TorchFunctionMode``): every torch function / Tensor
   method call during the inference, keyed by (function, caller file:line), with
   input/output dtypes and the python call chain. Calls made from the ORIGINAL model
   code (``models_pytorch/``, ``transformers/``) on floating tensors are the implicit
   float ops the module swap cannot see -- residual adds, position-embedding adds,
   RoPE, masks, SiLU, Euler steps, ... Calls made from ``full_graph_quant/int_sim``
   are the integer-simulation kernels themselves.

3. GEMM EXACTNESS (a few ``BridgedIntLinear`` sites): the module's fp32 GEMM over
   int16 codes vs the exact int64 GEMM, with TF32 as the model leaves it and with
   TF32 off; accumulator range vs 2**24 (fp32 exact) and 2**31 (int32); and the
   bf16 output carrier error in LSBs of the int16 grid.

4. RUNTIME GRAPHS (torchview + graphviz): the module / tensor-op graph recorded from
   the real forward pass, rendered to SVG. An overview of the whole inference plus
   full-depth graphs of one SigLIP layer, one VLM (prefix) layer, one action-expert
   (denoise) layer and one BridgedIntLinear, replayed on the inputs captured in (1).

    .venv/bin/python scripts/int16_graph_trace.py --model strict
    .venv/bin/python scripts/int16_graph_trace.py --model strict --skip-graphs

Outputs land in ``outputs/int16_graph_trace/<model>/``.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import pathlib
import subprocess
import sys
import time
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT.parent / ".tools"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
os.environ["PATH"] = f"{TOOLS / 'graphviz' / 'bin'}:{os.environ.get('PATH', '')}"

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.overrides import TorchFunctionMode  # noqa: E402

LOG = logging.getLogger("int16_graph_trace")
THIS_FILE = str(pathlib.Path(__file__).resolve())

# ----------------------------------------------------------------------------- op census

# Names that move / view / cast / inspect data but do no arithmetic on activations.
LAYOUT_OPS = {
    "view", "reshape", "transpose", "permute", "cat", "stack", "expand", "expand_as",
    "unsqueeze", "squeeze", "contiguous", "to", "float", "double", "half", "bfloat16",
    "long", "int", "bool", "clone", "flatten", "chunk", "split", "__getitem__", "__setitem__",
    "size", "shape", "dim", "numel", "detach", "item", "cpu", "cuda", "zeros", "ones",
    "full", "full_like", "zeros_like", "ones_like", "empty", "empty_like", "arange",
    "tensor", "as_tensor", "linspace", "is_floating_point", "type", "type_as", "device",
    "dtype", "ndim", "__len__", "requires_grad_", "is_contiguous", "repeat", "repeat_interleave",
    "tolist", "__iter__", "unbind", "narrow", "select", "index_select", "gather", "scatter",
    "masked_fill", "where", "nonzero", "argmax", "argmin", "sort", "topk", "eq", "ne", "lt",
    "le", "gt", "ge", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__bool__",
    "any", "all", "isfinite", "isnan", "logical_and", "logical_or", "__and__", "__or__",
    "__invert__", "copy_", "fill_", "zero_", "__float__", "__int__", "__index__", "numpy",
    "is_complex", "is_cuda", "__format__", "__repr__", "__hash__", "T", "mT", "t", "data",
    "grad", "requires_grad", "is_leaf", "storage_offset", "stride", "element_size", "nbytes",
    "layout", "is_sparse", "is_quantized", "is_meta", "is_nested", "get_device", "__array__",
    "new_zeros", "new_ones", "new_full", "new_empty", "new_tensor", "__deepcopy__", "__reduce_ex__",
    "__setstate__", "__getstate__", "__dlpack__", "__dlpack_device__", "amax", "amin", "max", "min",
    "normal", "randn", "rand", "manual_seed", "_has_compatible_shallow_copy_type", "unflatten",
    "movedim", "broadcast_to", "broadcast_tensors", "triu", "tril", "roll", "flip", "diag",
    "embedding", "clamp_min", "clamp_max",
}
# amax/amin/max/min appear above because here they are only used for calibration
# statistics, mask detection and softmax max-subtraction (an integer select); the
# report still lists every call so nothing is hidden.

# Integer-select style ops: fine on any dtype.
SELECT_OPS = {"where", "masked_fill", "clamp", "clamp_min", "clamp_max"}


def _is_internal(filename: str) -> bool:
    return (
        "/site-packages/torch/" in filename
        or "/torchview/" in filename
        or filename == THIS_FILE
        or "<frozen" in filename
        or "/contextlib.py" in filename
        or "/site-packages/jax/" in filename
        or "/typing.py" in filename
        or "/functools.py" in filename
    )


def _short(filename: str) -> str:
    for marker in ("/site-packages/", "/rivhat/"):
        if marker in filename:
            return filename.split(marker, 1)[1]
    return filename


def caller_chain(max_frames: int = 5) -> list[tuple[str, int, str]]:
    f = sys._getframe(2)  # noqa: SLF001
    chain: list[tuple[str, int, str]] = []
    while f is not None and len(chain) < max_frames:
        fn = f.f_code.co_filename
        if not _is_internal(fn):
            chain.append((_short(fn), f.f_lineno, f.f_code.co_name))
        f = f.f_back
    return chain


def _flat_tensors(x, out: list, depth: int = 0) -> list:
    if depth > 3:
        return out
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _flat_tensors(v, out, depth + 1)
    elif isinstance(x, dict):
        for v in x.values():
            _flat_tensors(v, out, depth + 1)
    return out


def _func_name(func) -> str:
    name = getattr(func, "__qualname__", None) or getattr(func, "__name__", None) or str(func)
    name = name.replace("_TensorBase.", "").replace("TensorBase.", "").replace("Tensor.", "")
    name = name.replace("_VariableFunctionsClass.", "").replace("torch.", "")
    if name.startswith("_C._nn."):
        name = name[len("_C._nn."):]
    return name


def origin_of(filename: str) -> str:
    if "full_graph_quant/" in filename:
        return "int_sim"
    if "models_pytorch/" in filename or filename.startswith("transformers/"):
        return "model"
    return "host"


class OpCensus(TorchFunctionMode):
    """Aggregates every torch call by (function, caller file:line)."""

    def __init__(self):
        super().__init__()
        self.recs: dict[tuple[str, str, int], dict] = {}
        self.n_calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        self.n_calls += 1
        name = _func_name(func)
        chain = caller_chain()
        if chain:
            file, line, fn = chain[0]
        else:
            file, line, fn = "?", 0, "?"
        key = (name, file, line)
        rec = self.recs.get(key)
        if rec is None:
            rec = self.recs[key] = {
                "func": name, "file": file, "line": line, "caller": fn,
                "chain": " < ".join(f"{c[2]}@{c[0].rsplit('/', 1)[-1]}:{c[1]}" for c in chain),
                "calls": 0, "in_dtypes": set(), "out_dtypes": set(), "origin": origin_of(file),
            }
        rec["calls"] += 1
        for t in _flat_tensors(args, []) + _flat_tensors(kwargs, []):
            rec["in_dtypes"].add(str(t.dtype).replace("torch.", ""))
        for t in _flat_tensors(out, []):
            rec["out_dtypes"].add(str(t.dtype).replace("torch.", ""))
        return out

    def classified_rows(self) -> list[dict]:
        rows = []
        for rec in self.recs.values():
            name = rec["func"]
            base = name.split(".")[-1]
            is_layout = base in LAYOUT_OPS or base.startswith("__") and base not in {
                "__add__", "__radd__", "__iadd__", "__sub__", "__rsub__", "__isub__", "__mul__",
                "__rmul__", "__imul__", "__truediv__", "__rtruediv__", "__itruediv__", "__floordiv__",
                "__rfloordiv__", "__matmul__", "__rmatmul__", "__pow__", "__rpow__", "__neg__",
                "__lshift__", "__rshift__", "__mod__",
            }
            float_in = any(d in ("float32", "float16", "bfloat16", "float64") for d in rec["in_dtypes"])
            int_in = any(d in ("int8", "int16", "int32", "int64", "uint8") for d in rec["in_dtypes"])
            kind = "layout" if is_layout else ("select" if base in SELECT_OPS else "arith")
            if kind == "arith":
                if rec["origin"] == "model" and float_in:
                    verdict = "FLOAT-ARITH-IN-MODEL-CODE"
                elif rec["origin"] == "int_sim" and float_in and not int_in:
                    verdict = "float-arith-in-int-sim"
                elif rec["origin"] == "int_sim" and float_in and int_in:
                    verdict = "mixed-arith-in-int-sim"
                elif rec["origin"] == "int_sim":
                    verdict = "int-arith"
                else:
                    verdict = "host"
            else:
                verdict = kind
            rows.append({**rec, "in_dtypes": ",".join(sorted(rec["in_dtypes"])),
                         "out_dtypes": ",".join(sorted(rec["out_dtypes"])), "kind": kind, "verdict": verdict})
        rows.sort(key=lambda r: (r["origin"], r["file"], r["line"], r["func"]))
        return rows


# ----------------------------------------------------------------------------- module census

class ModuleCensus:
    def __init__(self, model: nn.Module):
        self.model = model
        self.calls: dict[str, int] = collections.Counter()
        self.in_dtypes: dict[str, set] = collections.defaultdict(set)
        self.out_dtypes: dict[str, set] = collections.defaultdict(set)
        self.handles = []
        self.types = {n: type(m).__name__ for n, m in model.named_modules() if n}

    def _hook(self, name):
        def hook(mod, args, kwargs, out):
            self.calls[name] += 1
            for t in _flat_tensors(args, []) + _flat_tensors(kwargs, []):
                self.in_dtypes[name].add(str(t.dtype).replace("torch.", ""))
            for t in _flat_tensors(out, []):
                self.out_dtypes[name].add(str(t.dtype).replace("torch.", ""))
        return hook

    def attach(self):
        for name, mod in self.model.named_modules():
            if name:
                self.handles.append(mod.register_forward_hook(self._hook(name), with_kwargs=True))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def rows(self) -> list[dict]:
        return [{"module": n, "type": t, "calls": self.calls.get(n, 0),
                 "in_dtypes": ",".join(sorted(self.in_dtypes.get(n, ()))),
                 "out_dtypes": ",".join(sorted(self.out_dtypes.get(n, ())))}
                for n, t in self.types.items()]


# ----------------------------------------------------------------------------- GEMM exactness

GEMM_CHECK_SITES = (
    "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj",
    "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.13.mlp.fc1",
    "paligemma_with_expert.paligemma.model.multi_modal_projector.linear",
    "paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj",
    "paligemma_with_expert.paligemma.model.language_model.layers.9.mlp.down_proj",
    "paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj",
    "paligemma_with_expert.gemma_expert.model.layers.9.mlp.down_proj",
    "paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.dense",
    "action_in_proj",
    "action_out_proj",
    "time_mlp_in",
)


def gemm_check(name: str, mod, x: torch.Tensor, rows: int = 64) -> dict:
    """Replicate BridgedIntLinear.forward arithmetic and compare with the exact integer GEMM."""
    qmax = 32767 if mod.bits == 16 else 127
    x2 = x.float().reshape(-1, mod.in_features)[:rows]
    s_x = float(mod.act_scale.item())
    x_q = torch.round(x2 / s_x).clamp(-qmax, qmax)
    w_q = mod.weight_q.to(x_q.device)
    exact = x_q.to("cpu", torch.int64) @ w_q.to("cpu", torch.int64).T
    bias_acc = mod.bias_acc.cpu().long() if getattr(mod, "quantize_bias", False) else None
    if bias_acc is not None:
        exact = exact + bias_acc
    prev = torch.backends.cuda.matmul.allow_tf32
    out = {"module": name, "type": type(mod).__name__, "bits": mod.bits, "rows": int(x2.shape[0]),
           "K": mod.in_features, "N": mod.out_features, "compute_dtype": str(mod.compute_dtype).replace("torch.", ""),
           "tf32_flag_as_model_leaves_it": bool(prev),
           "float32_matmul_precision": torch.get_float32_matmul_precision()}
    try:
        for label, flag in (("as_model", prev), ("tf32_off", False)):
            torch.backends.cuda.matmul.allow_tf32 = flag
            acc = torch.matmul(x_q, w_q.float().T)
            if bias_acc is not None:
                acc = acc + bias_acc.to(acc.device, acc.dtype)
            d = (acc.double().cpu() - exact.double()).abs()
            out[f"{label}_max_abs_err_acc_units"] = float(d.max())
            out[f"{label}_frac_rows_cols_inexact"] = float((d > 0).float().mean())
            out[f"{label}_max_rel_err"] = float((d / exact.double().abs().clamp_min(1)).max())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    amax = int(exact.abs().max())
    out["acc_abs_max"] = amax
    out["acc_exceeds_2^24_fp32_exact_range"] = amax > (1 << 24)
    out["acc_exceeds_int32"] = amax > (1 << 31) - 1
    # bf16 carrier: dequantized output as the next module receives it
    s_w = mod.weight_scale.double().cpu()
    y = exact.double() * s_x * (s_w.view(1, -1) if s_w.ndim == 1 else s_w)
    y_c = y.float().to(mod.compute_dtype).float().double()
    lsb = float(y.abs().max()) / qmax if float(y.abs().max()) > 0 else 1.0
    out["carrier_roundtrip_max_err_in_int16_lsb_of_output_range"] = float((y_c - y).abs().max() / lsb)
    out["carrier_roundtrip_max_rel_err"] = float(((y_c - y).abs() / y.abs().clamp_min(1e-30)).max())
    return out


# ----------------------------------------------------------------------------- torchview graphs

def _count_graph(src: str) -> tuple[int, int]:
    edges = sum(1 for line in src.splitlines() if "->" in line)
    nodes = sum(1 for line in src.splitlines() if "[label=" in line or "label=<" in line)
    return nodes, edges


_DROPPED_EDGES = {"n": 0}


def _patch_torchview_render_edges() -> None:
    """torchview's render_edges raises KeyError when an edge endpoint was never emitted as a
    node (happens on whole-model graphs here, rolled or not). Skip and count those edges
    instead of losing the whole graph."""
    from torchview.computation_graph import ComputationGraph

    if getattr(ComputationGraph, "_patched_render_edges", False):
        return

    def render_edges(self) -> None:
        edge_counter: dict[tuple[int, int], int] = {}
        for tail, head in self.edge_list:
            if tail.node_id not in self.id_dict or head.node_id not in self.id_dict:
                _DROPPED_EDGES["n"] += 1
                continue
            edge_id = self.id_dict[tail.node_id], self.id_dict[head.node_id]
            edge_counter[edge_id] = edge_counter.get(edge_id, 0) + 1
            self.add_edge(edge_id, edge_counter[edge_id])

    ComputationGraph.render_edges = render_edges
    ComputationGraph._patched_render_edges = True


def render_graph(name: str, module: nn.Module, kwargs: dict, out_dir: pathlib.Path, *, depth,
                 hide_module_functions: bool, roll: bool, expand_nested: bool = True,
                 dot_timeout: int = 900, graph_dir: str = "TB") -> dict:
    from torchview import draw_graph

    _patch_torchview_render_edges()
    _DROPPED_EDGES["n"] = 0
    t0 = time.time()
    info = {"graph": name, "depth": depth, "roll": roll, "hide_module_functions": hide_module_functions}
    try:
        g = draw_graph(
            module, input_data=kwargs, depth=depth, device="cuda", expand_nested=expand_nested,
            hide_module_functions=hide_module_functions, hide_inner_tensors=True, roll=roll,
            show_shapes=True, graph_name=name, graph_dir=graph_dir,
        )
    except Exception as e:  # noqa: BLE001
        if roll:
            # torchview's roll mode renames node ids and can lose edges on large graphs
            # (KeyError in render_edges); the unrolled graph is bigger but always consistent.
            LOG.warning("torchview failed for %s with roll=True (%s); retrying unrolled", name, e)
            return render_graph(name, module, kwargs, out_dir, depth=depth,
                                hide_module_functions=hide_module_functions, roll=False,
                                expand_nested=expand_nested, dot_timeout=dot_timeout, graph_dir=graph_dir)
        info["error"] = f"{type(e).__name__}: {e}"
        LOG.exception("torchview failed for %s", name)
        return info
    src = g.visual_graph.source
    gv = out_dir / f"{name}.gv"
    gv.write_text(src)
    info["record_s"] = round(time.time() - t0, 1)
    info["nodes"], info["edges"] = _count_graph(src)
    info["edges_dropped_missing_endpoint"] = _DROPPED_EDGES["n"]
    t1 = time.time()
    for fmt in ("svg", "png"):
        try:
            subprocess.run(["dot", f"-T{fmt}", "-o", str(out_dir / f"{name}.{fmt}"), str(gv)],
                           check=True, timeout=dot_timeout, capture_output=True)
            info[fmt] = str(out_dir / f"{name}.{fmt}")
        except subprocess.TimeoutExpired:
            info[f"{fmt}_error"] = f"dot timed out after {dot_timeout}s"
            break
        except subprocess.CalledProcessError as e:
            info[f"{fmt}_error"] = e.stderr.decode(errors="replace")[-500:]
            break
    info["render_s"] = round(time.time() - t1, 1)
    LOG.info("graph %s: %s", name, info)
    return info


def redirect_forward_through_call(mod: nn.Module) -> None:
    """Make ``mod.forward(...)`` behave like ``mod(...)``.

    pi0_pytorch / gemma_pytorch call ``paligemma_with_expert.forward``, ``language_model.forward``
    and ``gemma_expert.model.forward`` directly, which bypasses ``nn.Module.__call__`` -- so forward
    hooks never fire for them and torchview records their children one level too shallow (every
    Gemma layer's integer ops land at depth 3). The redirect drops the instance attribute for the
    duration of the inner call so ``__call__`` resolves the class-level forward (which is also
    where int_residual's PaliGemmaWithExpertModel.forward wrapper lives).
    """

    def forward(*args, **kwargs):
        del mod.forward
        try:
            return nn.Module.__call__(mod, *args, **kwargs)
        finally:
            mod.forward = forward

    mod.forward = forward


class _Replay(nn.Module):
    """Call a captured submodule with captured kwargs so torchview records it as the root."""

    def __init__(self, mod: nn.Module):
        super().__init__()
        self.mod = mod

    def forward(self, **kwargs):
        return self.mod(**kwargs)


# ----------------------------------------------------------------------------- main

def _tsv(path: pathlib.Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="strict", choices=("strict", "hybrid", "hybrid_v2"))
    ap.add_argument("--out-dir", type=pathlib.Path)
    ap.add_argument("--num-steps", type=int, default=8)
    ap.add_argument("--skip-graphs", action="store_true")
    ap.add_argument("--overview-depth", type=int, default=3)
    ap.add_argument("--deep-overview", action="store_true", help="also try a depth-4 rolled overview (slow)")
    ap.add_argument("--only-overview", action="store_true", help="skip the single-layer replay graphs")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)

    import model_check
    from openpi.full_graph_quant.int_sim import int_boundary, int_residual, int_rope, int_attention
    from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to

    out_dir = a.out_dir or REPO_ROOT / "outputs" / "int16_graph_trace" / a.model
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    t0 = time.time()
    _, model, extra = model_check.build(a.model, device)
    LOG.info("built %s in %.0fs %s", a.model, time.time() - t0, extra)
    model.eval()
    for m in (model.paligemma_with_expert, model.paligemma_with_expert.paligemma.language_model,
              model.paligemma_with_expert.gemma_expert.model):
        redirect_forward_through_call(m)

    obs = obs_to(load_calib(1)[0], device)
    torch.manual_seed(0)
    noise = torch.randn(1, model.config.action_horizon, model.config.action_dim, device=device)

    # ---- capture inputs of the layers we want to replay in deep graphs, and run GEMM checks
    captured: dict[str, tuple[tuple, dict]] = {}
    gemm_rows: list[dict] = []
    pwe = model.paligemma_with_expert
    replay_targets = {
        "siglip_layer0": pwe.paligemma.model.vision_tower.vision_model.encoder.layers[0],
        "vlm_layer0_prefix": pwe.paligemma.model.language_model.layers[0],
        "expert_layer0_denoise": pwe.gemma_expert.model.layers[0],
        "expert_layer0_attention": pwe.gemma_expert.model.layers[0].self_attn,
        "bridged_int_linear_expert_q_proj": pwe.gemma_expert.model.layers[0].self_attn.q_proj,
        "bridged_int_rmsnorm_expert_adarms": pwe.gemma_expert.model.layers[0].input_layernorm,
        "bridged_int_gemma_mlp_expert": pwe.gemma_expert.model.layers[0].mlp,
        "int_flow_euler": None,
    }
    handles = []

    def _capture(key):
        def pre(mod, args, kwargs):
            if key not in captured:
                captured[key] = (
                    tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args),
                    {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()},
                )
        return pre

    for key, mod in replay_targets.items():
        if mod is not None:
            handles.append(mod.register_forward_pre_hook(_capture(key), with_kwargs=True))
    name_to_mod = dict(model.named_modules())
    done_gemm: set[str] = set()

    def _gemm_pre(name):
        def pre(mod, args):
            if name not in done_gemm and args and torch.is_tensor(args[0]):
                done_gemm.add(name)
                gemm_rows.append(gemm_check(name, mod, args[0]))
        return pre

    for name in GEMM_CHECK_SITES:
        if name in name_to_mod and type(name_to_mod[name]).__name__ == "BridgedIntLinear":
            handles.append(name_to_mod[name].register_forward_pre_hook(_gemm_pre(name)))

    # ---- pass 1: capture layer inputs + GEMM exactness checks (own inference, so the
    # checks' arithmetic cannot leak into the op census below)
    t1 = time.time()
    with torch.no_grad():
        model.sample_actions(device, obs, noise=noise.clone(), num_steps=a.num_steps)
    for h in handles:
        h.remove()
    LOG.info("capture/GEMM-check inference: %.1fs, %d GEMM sites checked", time.time() - t1, len(gemm_rows))

    # ---- pass 2: module hooks + op census, one real inference
    mc = ModuleCensus(model)
    mc.attach()
    census = OpCensus()
    t1 = time.time()
    with torch.no_grad(), census:
        actions = model.sample_actions(device, obs, noise=noise.clone(), num_steps=a.num_steps)
    LOG.info("census inference: %.1fs, %d torch calls, %d distinct (func, site)",
             time.time() - t1, census.n_calls, len(census.recs))
    mc.detach()

    # glue-state facts that modules cannot show
    sites = sorted(int_residual._SITES.keys(), key=lambda k: (k.split(":")[0], int(k.split(":")[1])))  # noqa: SLF001
    glue = {
        "residual_sites_frozen": {k: sum(1 for s in sites if s.startswith(k + ":")) for k in ("vis", "prefix", "suffix", "dual")},
        "residual_counters_after_inference": dict(int_residual._COUNTERS),  # noqa: SLF001
        "adarms_table_keys": sorted(int_boundary._TABLE.keys()),  # noqa: SLF001
        "adarms_table_enabled": bool(int_boundary._ENABLED),  # noqa: SLF001
        "rope_heads": {k: (None if v is None else int(v.numel())) for k, v in int_rope._SCALE.items()},  # noqa: SLF001
        "attn_scale_heads": None if int_attention._Q_SCALE is None else int(int_attention._Q_SCALE.numel()),  # noqa: SLF001
        "attn_bits": int_attention._ATTN_BITS,  # noqa: SLF001
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "actions_shape": list(actions.shape),
        "actions_dtype": str(actions.dtype),
    }

    # ---- write census outputs
    mrows = mc.rows()
    _tsv(out_dir / "modules.tsv", mrows, ["module", "type", "calls", "in_dtypes", "out_dtypes"])
    by_type = collections.defaultdict(lambda: {"modules": 0, "called": 0, "calls": 0, "out_dtypes": set()})
    for r in mrows:
        d = by_type[r["type"]]
        d["modules"] += 1
        d["called"] += int(r["calls"] > 0)
        d["calls"] += r["calls"]
        d["out_dtypes"] |= set(r["out_dtypes"].split(",")) - {""}
    type_rows = [{"type": t, **{k: (",".join(sorted(v)) if isinstance(v, set) else v) for k, v in d.items()}}
                 for t, d in sorted(by_type.items(), key=lambda kv: -kv[1]["calls"])]
    _tsv(out_dir / "module_types.tsv", type_rows, ["type", "modules", "called", "calls", "out_dtypes"])
    unused = [r for r in mrows if r["calls"] == 0 and r["type"] not in ("ModuleList", "ModuleDict", "Sequential")]

    orows = census.classified_rows()
    _tsv(out_dir / "ops.tsv", orows, ["origin", "verdict", "func", "calls", "in_dtypes", "out_dtypes", "file", "line", "caller", "chain"])
    model_float = [r for r in orows if r["verdict"] == "FLOAT-ARITH-IN-MODEL-CODE"]
    _tsv(out_dir / "implicit_float_ops_in_model_code.tsv", model_float,
         ["func", "calls", "in_dtypes", "out_dtypes", "file", "line", "caller", "chain"])
    intsim_float = [r for r in orows if r["verdict"] in ("float-arith-in-int-sim", "mixed-arith-in-int-sim")]
    _tsv(out_dir / "float_ops_inside_int_sim.tsv", intsim_float,
         ["verdict", "func", "calls", "in_dtypes", "out_dtypes", "file", "line", "caller", "chain"])
    _tsv(out_dir / "gemm_exactness.tsv", gemm_rows, list(gemm_rows[0].keys()) if gemm_rows else ["module"])
    (out_dir / "glue_state.json").write_text(json.dumps(glue, indent=2, default=str))

    summary = {
        "model": a.model, "num_steps": a.num_steps, "torch_calls": census.n_calls,
        "distinct_op_sites": len(census.recs), "modules": len(mrows),
        "modules_never_called": [f"{r['module']} ({r['type']})" for r in unused],
        "float_arith_sites_in_model_code": len(model_float),
        "float_arith_calls_in_model_code": sum(r["calls"] for r in model_float),
        "float_or_mixed_arith_sites_inside_int_sim": len(intsim_float),
        "gemm_checks": gemm_rows, "glue": glue,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    LOG.info("census written to %s", out_dir)

    if a.skip_graphs:
        return

    # ---- torchview graphs
    from transformers.cache_utils import DynamicCache

    graph_infos = []

    # Overview of the whole inference. PI0Pytorch gets a forward so it shows up as a node.
    keys = list(obs.images.keys())

    def _pi0_forward(self, img0, img1, img2, state, tokens, token_mask, noise):
        from openpi.models import model as _model
        o = _model.Observation(
            images=dict(zip(keys, (img0, img1, img2))),
            image_masks={k: torch.ones(1, dtype=torch.bool, device=img0.device) for k in keys},
            state=state, tokenized_prompt=tokens, tokenized_prompt_mask=token_mask,
        )
        return self.sample_actions(img0.device.type, o, noise=noise, num_steps=a.num_steps)

    model.forward = types.MethodType(_pi0_forward, model)
    overview_inputs = {
        "img0": obs.images[keys[0]], "img1": obs.images[keys[1]], "img2": obs.images[keys[2]],
        "state": obs.state, "tokens": obs.tokenized_prompt, "token_mask": obs.tokenized_prompt_mask,
        "noise": noise.clone(),
    }
    graph_infos.append(render_graph(
        f"overview_depth{a.overview_depth}", model, overview_inputs, out_dir, depth=a.overview_depth,
        hide_module_functions=True, roll=True))

    # Deep graphs on captured real inputs. Reset the residual-site cursors so the
    # patched adds resolve to frozen sites exactly as in the real forward.
    def _replay(name, key, *, depth, hide_fn, roll=False, fix=None, graph_dir="TB"):
        if key not in captured:
            graph_infos.append({"graph": name, "error": f"no captured inputs for {key}"})
            return
        args, kwargs = captured[key]
        mod = replay_targets[key]
        if fix:
            kwargs = fix(dict(kwargs))
        if args:
            # map positional args to the forward's parameter names
            import inspect
            params = [p for p in inspect.signature(mod.forward).parameters if p not in ("self",)]
            kwargs = {**dict(zip(params, args)), **kwargs}
        graph_infos.append(render_graph(name, _Replay(mod), kwargs, out_dir, depth=depth,
                                        hide_module_functions=hide_fn, roll=roll, graph_dir=graph_dir))

    if a.only_overview:
        if a.deep_overview:
            graph_infos.append(render_graph(
                "overview_depth4", model, overview_inputs, out_dir, depth=4,
                hide_module_functions=True, roll=False, dot_timeout=1800))
        (out_dir / "graphs_overview.json").write_text(json.dumps(graph_infos, indent=2, default=str))
        LOG.info("graphs: %s", json.dumps(graph_infos, indent=1, default=str))
        return

    int_residual._COUNTERS["vis"] = 1  # noqa: SLF001  (site vis:0 is the position-embedding add)
    _replay("siglip_layer0_full", "siglip_layer0", depth=100, hide_fn=True)

    def _fresh_cache(kw):
        if "past_key_value" in kw and kw["past_key_value"] is not None:
            kw["past_key_value"] = DynamicCache()
        return kw

    int_residual._KIND = "prefix"  # noqa: SLF001
    int_residual._COUNTERS["prefix"] = 0  # noqa: SLF001
    _replay("vlm_layer0_prefix_full", "vlm_layer0_prefix", depth=100, hide_fn=True, fix=_fresh_cache)

    int_residual._KIND = "suffix"  # noqa: SLF001
    int_residual._COUNTERS["suffix"] = 0  # noqa: SLF001
    _replay("expert_layer0_denoise_full", "expert_layer0_denoise", depth=100, hide_fn=True)
    _replay("expert_layer0_attention_ops", "expert_layer0_attention", depth=100, hide_fn=True)
    _replay("bridged_int_linear_ops", "bridged_int_linear_expert_q_proj", depth=100, hide_fn=False)
    _replay("bridged_int_rmsnorm_adarms_ops", "bridged_int_rmsnorm_expert_adarms", depth=100, hide_fn=False)
    _replay("bridged_int_gemma_mlp_ops", "bridged_int_gemma_mlp_expert", depth=100, hide_fn=True)

    if a.deep_overview:
        graph_infos.append(render_graph(
            "overview_depth4_rolled", model, overview_inputs, out_dir, depth=4,
            hide_module_functions=True, roll=True, dot_timeout=1800))

    (out_dir / "graphs.json").write_text(json.dumps(graph_infos, indent=2, default=str))
    LOG.info("graphs: %s", json.dumps(graph_infos, indent=1, default=str))


if __name__ == "__main__":
    assert torch.cuda.is_available(), "needs CUDA"
    main()
