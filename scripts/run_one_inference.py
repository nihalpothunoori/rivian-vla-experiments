"""Build a model line and run exactly one sample_actions (8 Euler steps) on calibration sample 0.

No instrumentation here. Point a profiler at this script, e.g.

    pyinstrument -i 0.0002 -r session -o out.pyisession scripts/run_one_inference.py --model strict
"""
import argparse, pathlib, sys
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "scripts"):
    sys.path.insert(0, str(p))
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="strict"); ap.add_argument("--num-steps", type=int, default=8)
ap.add_argument("--pyinstrument", action="store_true", help="profile the 2nd (warm) inference with pyinstrument and write its HTML/text call trees")
a = ap.parse_args()
if a.model == "teacher":
    from openpi.full_graph_quant.fp_model import load_fp_model  # eager bf16 teacher (model_check's is torch.compile'd)
    model = load_fp_model("cuda")
else:
    import model_check
    _, model, _ = model_check.build(a.model, "cuda")
model.eval()
from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to
obs = obs_to(load_calib(1)[0], "cuda"); torch.manual_seed(0)
noise = torch.randn(1, model.config.action_horizon, model.config.action_dim, device="cuda")
with torch.no_grad():
    model.sample_actions("cuda", obs, noise=noise, num_steps=a.num_steps)   # warm-up (CUDA init, autotune)
print("inference done")

if a.pyinstrument:
    # Stock pyinstrument around the second, warm inference only (the model build would otherwise be
    # 98% of the samples). Rendering is pyinstrument's own; the only input is which file paths to show.
    from pyinstrument import Profiler
    from pyinstrument.renderers import HTMLRenderer, ConsoleRenderer
    SHOW = (r".*(full_graph_quant/int_sim|openpi/models_pytorch|transformers/models/(gemma|siglip|paligemma)|"
            r"torch/nn/functional\.py|torch/nn/modules/(linear|conv|sparse|normalization|activation)\.py|transformers/activations\.py)")
    opts = {"hide_regex": r".*", "show_regex": SHOW, "filter_threshold": 0.0}
    prof = Profiler(interval=0.0001)
    prof.start()
    with torch.no_grad():
        model.sample_actions("cuda", obs, noise=noise, num_steps=a.num_steps)
    prof.stop()
    out = REPO_ROOT / "outputs" / "int16_graph_trace" / a.model
    prof.last_session.save(str(out / "pyinstrument_inference.pyisession"))
    html = HTMLRenderer()
    html.preprocessor_options.update(opts)
    (out / "pyinstrument_calltree.html").write_text(prof.output(html))
    (out / "pyinstrument_calltree.txt").write_text(prof.output(ConsoleRenderer(unicode=True, color=False, processor_options=opts)))
    print("pyinstrument written:", out / "pyinstrument_calltree.html")
