"""Call graph of the int modules and int functions that execute during one inference.

A deterministic ``sys.setprofile`` hook records every Python call into the quantization code
(``full_graph_quant/int_sim``) or the model code (``models_pytorch``, the HF gemma / siglip /
paligemma modules). For each such call it emits the chain of those frames above it, skipping
torch / Python internals in between, as a Brendan-Gregg folded stack with count 1. gprof2dot
reads the folded stacks (``-f collapse``) and Graphviz draws the call graph. Node label =
``file.py:Class.method``, the number on a node is how many times it was called, edges are
caller → callee with call counts. No tensor ops, no shapes.

    .venv/bin/python scripts/int_callgraph.py --model strict
"""
import argparse, collections, logging, os, pathlib, subprocess, sys, time
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "scripts"):
    sys.path.insert(0, str(p))
os.environ["PATH"] = f"{REPO_ROOT.parent / '.tools' / 'graphviz' / 'bin'}:{os.environ.get('PATH', '')}"
import torch

ALLOWED = ("full_graph_quant/int_sim/", "openpi/models_pytorch/", "transformers/models/gemma/",
           "transformers/models/siglip/", "transformers/models/paligemma/")
SKIP_NAMES = {"<listcomp>", "<genexpr>", "<lambda>", "<dictcomp>", "<setcomp>", "_apply_checkpoint"}


def label(code) -> str | None:
    fn = code.co_filename
    if not any(a in fn for a in ALLOWED) or code.co_name in SKIP_NAMES:
        return None
    return f"{fn.rsplit('/', 1)[-1]}:{code.co_qualname}"


class FoldedRecorder:
    def __init__(self):
        self.counts = collections.Counter()

    def __call__(self, frame, event, arg):
        if event != "call":
            return
        me = label(frame.f_code)
        if me is None:
            return
        chain = [me]
        f = frame.f_back
        while f is not None:
            lb = label(f.f_code)
            if lb is not None:
                chain.append(lb)
            f = f.f_back
        self.counts[";".join(reversed(chain))] += 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="strict"); ap.add_argument("--num-steps", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    log = logging.getLogger("int_callgraph")
    import model_check
    from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to
    out = REPO_ROOT / "outputs" / "int16_graph_trace" / a.model
    t0 = time.time(); _, model, _ = model_check.build(a.model, "cuda"); log.info("built in %.0fs", time.time() - t0)
    model.eval()
    obs = obs_to(load_calib(1)[0], "cuda"); torch.manual_seed(0)
    noise = torch.randn(1, model.config.action_horizon, model.config.action_dim, device="cuda")
    rec = FoldedRecorder()
    t1 = time.time()
    sys.setprofile(rec)
    try:
        with torch.no_grad():
            model.sample_actions("cuda", obs, noise=noise, num_steps=a.num_steps)
    finally:
        sys.setprofile(None)
    log.info("profiled inference in %.1fs: %d distinct stacks, %d calls", time.time() - t1, len(rec.counts), sum(rec.counts.values()))
    folded = out / "int_callgraph.folded"
    folded.write_text("\n".join(f"{k} {v}" for k, v in rec.counts.items()) + "\n")
    dot = out / "int_callgraph.dot"
    subprocess.run(["gprof2dot", "-f", "collapse", "-n", "0", "-e", "0", "--node-label=self-time", "--time-format=%d",
                    "--skew", "0.3", "-o", str(dot), str(folded)], check=True)
    for fmt in ("svg", "png"):
        subprocess.run(["dot", f"-T{fmt}", "-o", str(out / f"int_callgraph.{fmt}"), str(dot)], check=True, timeout=600)
    nodes = sum(1 for line in dot.read_text().splitlines() if "label=" in line and "->" not in line)
    log.info("wrote %s (.dot/.svg/.png): %d nodes", out / "int_callgraph", nodes)


if __name__ == "__main__":
    main()
