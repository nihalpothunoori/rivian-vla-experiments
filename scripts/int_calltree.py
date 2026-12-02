"""Call TREE of every module forward and every quantization function executed in one inference.

Recording: ``sys.setprofile`` sees every Python call. Calls into model code (openpi
models_pytorch, HF gemma/siglip/paligemma), quantization code (full_graph_quant/int_sim), float
compute leaves (torch.nn.modules.{linear,conv,sparse,normalization,activation}, torch.nn.functional,
transformers.activations) are kept; torch internals in between are skipped. Each kept call records
the chain of kept frames above it (a folded stack). The folded stacks form a prefix tree, which
Graphviz draws left-to-right: one node per distinct call path, labelled ``file.py:Class.method``
with its call count. A tree has no cross edges, so "what calls what" is a straight line.

Colors: teal = full_graph_quant/int_sim (integer implementation), gray = model container code,
coral = float compute leaf (torch nn module forward / functional op / HF activation). In the int
model, every coral node is a float op that was NOT replaced.

Run each model in its own process: the int build patches HF classes process-wide.

    .venv/bin/python scripts/int_calltree.py --model strict
    .venv/bin/python scripts/int_calltree.py --model teacher
"""
import argparse, collections, logging, os, pathlib, subprocess, sys, time
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "scripts"):
    sys.path.insert(0, str(p))
os.environ["PATH"] = f"{REPO_ROOT.parent / '.tools' / 'graphviz' / 'bin'}:{os.environ.get('PATH', '')}"
import torch

INT_PATHS = ("full_graph_quant/int_sim/",)
MODEL_PATHS = ("openpi/models_pytorch/", "transformers/models/gemma/", "transformers/models/siglip/",
               "transformers/models/paligemma/")
FLOAT_LEAF_PATHS = ("torch/nn/modules/linear.py", "torch/nn/modules/conv.py", "torch/nn/modules/sparse.py",
                    "torch/nn/modules/normalization.py", "torch/nn/modules/activation.py",
                    "torch/nn/functional.py", "transformers/activations.py")
SKIP_NAMES = {"<listcomp>", "<genexpr>", "<lambda>", "<dictcomp>", "<setcomp>", "extra_repr", "__repr__",
              "_get_name", "named_modules", "named_parameters", "parameters", "buffers", "modules", "children",
              "named_children", "named_buffers", "__getattr__", "__setattr__", "__init__", "to", "eval", "train",
              "_apply", "state_dict", "_save_to_state_dict", "register_buffer", "register_forward_pre_hook",
              "register_forward_hook", "_apply_checkpoint", "_has_torch_function_unary", "_has_torch_function_variadic",
              "has_torch_function", "handle_torch_function", "_get_softmax_dim", "_in_projection_packed",
              "_verify_batch_size", "_pad", "_pair", "_single", "_triple", "__len__", "__iter__", "__getitem__"}
FLOAT_LEAF_KEEP_FUNCTIONAL = {"softmax", "layer_norm", "silu", "gelu", "embedding", "linear", "conv2d", "rms_norm",
                              "dropout", "scaled_dot_product_attention", "pad", "interpolate", "mse_loss",
                              "group_norm", "normalize", "log_softmax", "relu", "sigmoid", "tanh"}


def classify(filename: str) -> str | None:
    if any(a in filename for a in INT_PATHS):
        return "int"
    if any(a in filename for a in MODEL_PATHS):
        return "model"
    if any(filename.endswith(a) for a in FLOAT_LEAF_PATHS):
        return "float"
    return None


def label(code):
    cat = classify(code.co_filename)
    if cat is None or code.co_name in SKIP_NAMES or code.co_name.startswith("_"):
        if cat is None or code.co_name in SKIP_NAMES:
            return None
        # keep private helpers only for int_sim and model code (e.g. _residual_add, _int_add, _patched_*)
        if cat == "float":
            return None
    if cat == "float" and code.co_filename.endswith("functional.py") and code.co_name not in FLOAT_LEAF_KEEP_FUNCTIONAL:
        return None
    return cat, f"{code.co_filename.rsplit('/', 1)[-1]}:{code.co_qualname}"


class FoldedRecorder:
    def __init__(self):
        self.counts = collections.Counter()
        self.cat = {}

    def __call__(self, frame, event, arg):
        if event != "call":
            return
        me = label(frame.f_code)
        if me is None:
            return
        chain = [me[1]]
        self.cat[me[1]] = me[0]
        f = frame.f_back
        while f is not None:
            lb = label(f.f_code)
            if lb is not None:
                chain.append(lb[1])
                self.cat[lb[1]] = lb[0]
            f = f.f_back
        self.counts[tuple(reversed(chain))] += 1


COLORS = {"int": ('"#E1F5EE"', '"#0F6E56"', '"#04342C"'), "model": ('"#F1EFE8"', '"#5F5E5A"', '"#2C2C2A"'),
          "float": ('"#FAECE7"', '"#993C1D"', '"#4A1B0C"')}


def write_tree(counts, cats, out_stem: pathlib.Path, title: str):
    # prefix tree: node per distinct path; count = how many times THIS function was called on this path
    nodes: dict[tuple, int] = collections.Counter()
    for path, c in counts.items():
        for i in range(1, len(path) + 1):
            nodes.setdefault(path[:i], 0)
        nodes[path] += c
    out_stem.with_suffix(".folded").write_text("\n".join(";".join(k) + f" {v}" for k, v in counts.items()) + "\n")
    ids = {p: f"n{i}" for i, p in enumerate(sorted(nodes))}
    lines = ['digraph T { rankdir=LR; nodesep=0.08; ranksep=0.5; splines=polyline; ordering=out;',
             f'label="{title}"; labelloc=t; fontname="Helvetica"; fontsize=14;',
             'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10 margin="0.08,0.03"]; edge [color="#888780" arrowsize=0.6];']
    for p in sorted(nodes):
        fill, border, font = COLORS[cats[p[-1]]]
        lines.append(f'{ids[p]} [label="{p[-1]}  ×{nodes[p]}" fillcolor={fill} color={border} fontcolor={font}];')
        if len(p) > 1:
            lines.append(f"{ids[p[:-1]]} -> {ids[p]};")
    lines.append("}")
    out_stem.with_suffix(".dot").write_text("\n".join(lines))
    for fmt in ("svg", "png"):
        subprocess.run(["dot", f"-T{fmt}", "-o", str(out_stem.with_suffix("." + fmt)), str(out_stem.with_suffix(".dot"))], check=True, timeout=900)
    # indented text version
    txt = []
    for p in sorted(nodes):
        txt.append(f"{'  ' * (len(p) - 1)}{p[-1]}  x{nodes[p]}  [{cats[p[-1]]}]")
    out_stem.with_suffix(".txt").write_text("\n".join(txt) + "\n")
    leaves = sorted({(cats[p[-1]], p[-1]) for p in counts})
    out_stem.with_name(out_stem.name + "_leaves.txt").write_text(
        "\n".join(f"{c:5s} {n}" for c, n in leaves) + "\n")
    return len(nodes), leaves


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="strict"); ap.add_argument("--num-steps", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    log = logging.getLogger("int_calltree")
    import model_check
    from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to
    out = REPO_ROOT / "outputs" / "int16_graph_trace" / a.model
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.model == "teacher":
        # eager bf16 teacher: model_check's teacher is torch.compile(mode="max-autotune"), which both
        # autotunes for ~30 min under a profile hook and hides the Python-level module calls.
        from openpi.full_graph_quant.fp_model import load_fp_model
        model = load_fp_model("cuda")
    else:
        _, model, _ = model_check.build(a.model, "cuda")
    log.info("built %s in %.0fs", a.model, time.time() - t0)
    model.eval()
    obs = obs_to(load_calib(1)[0], "cuda"); torch.manual_seed(0)
    noise = torch.randn(1, model.config.action_horizon, model.config.action_dim, device="cuda")
    rec = FoldedRecorder()
    sys.setprofile(rec)
    try:
        with torch.no_grad():
            model.sample_actions("cuda", obs, noise=noise, num_steps=a.num_steps)
    finally:
        sys.setprofile(None)
    log.info("%d distinct call paths, %d calls", len(rec.counts), sum(rec.counts.values()))
    n, leaves = write_tree(rec.counts, rec.cat, out / "calltree", f"{a.model}: call tree of one inference (file:Class.method ×calls). teal=int_sim  gray=model code  coral=float compute leaf")
    log.info("wrote %s (.svg/.png/.dot/.txt): %d nodes; %d distinct leaves (%d float)", out / "calltree", n, len(leaves), sum(1 for c, _ in leaves if c == "float"))


if __name__ == "__main__":
    main()
