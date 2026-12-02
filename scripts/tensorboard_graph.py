"""Export the built quantized model's graph to TensorBoard via SummaryWriter.add_graph.

TensorBoard JIT-traces the real forward (here: sample_actions with one Euler step) and renders
an interactive graph whose collapsible groups are the actual nn.Module hierarchy, with the
traced ops inside each module. Nothing here decides what the nodes are.

    .venv/bin/python scripts/tensorboard_graph.py --model strict
    tensorboard --logdir outputs/int16_graph_trace/strict/tb --port 6006
"""
import argparse, logging, pathlib, sys, time, types
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "scripts"):
    sys.path.insert(0, str(p))
import torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="strict")
ap.add_argument("--num-steps", type=int, default=1, help="power of two; 1 keeps the trace small")
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
log = logging.getLogger("tensorboard_graph")

import model_check
from int16_graph_trace import redirect_forward_through_call
from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to
from openpi.models import model as _model
from torch.utils.tensorboard import SummaryWriter

t0 = time.time()
_, model, _ = model_check.build(a.model, "cuda")
log.info("built in %.0fs", time.time() - t0)
model.eval()
pwe = model.paligemma_with_expert
for m in (pwe, pwe.paligemma.language_model, pwe.gemma_expert.model):
    redirect_forward_through_call(m)

obs = obs_to(load_calib(1)[0], "cuda")
keys = list(obs.images.keys())
torch.manual_seed(0)
noise = torch.randn(1, model.config.action_horizon, model.config.action_dim, device="cuda")

def forward(self, img0, img1, img2, state, tokens, token_mask, noise):
    o = _model.Observation(images=dict(zip(keys, (img0, img1, img2))),
                           image_masks={k: torch.ones(1, dtype=torch.bool, device=img0.device) for k in keys},
                           state=state, tokenized_prompt=tokens, tokenized_prompt_mask=token_mask)
    return self.sample_actions("cuda", o, noise=noise, num_steps=a.num_steps)

model.forward = types.MethodType(forward, model)
inputs = (obs.images[keys[0]], obs.images[keys[1]], obs.images[keys[2]], obs.state,
          obs.tokenized_prompt, obs.tokenized_prompt_mask, noise)
logdir = REPO_ROOT / "outputs" / "int16_graph_trace" / a.model / "tb"
w = SummaryWriter(str(logdir))
t1 = time.time()
with torch.no_grad():
    w.add_graph(model, inputs, use_strict_trace=False)
w.close()
log.info("graph written to %s in %.0fs", logdir, time.time() - t1)
