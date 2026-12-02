"""Readable per-layer runtime graphs: module boxes + only the non-module (patched) ops between them.

torchview records one real forward of a captured layer input; depth=1 keeps every submodule as a
single box, so the loose nodes you see between boxes are exactly the function patches: the
integer residual add, integer RoPE and the integer attention core. depth=2 on GemmaAttention
shows the q/k/v/o projections as boxes with the RoPE + attention ops between them.

    .venv/bin/python scripts/layer_graphs_depth1.py --model strict
"""
import argparse, logging, pathlib, sys, time
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "scripts"):
    sys.path.insert(0, str(p))
import torch
from int16_graph_trace import _Replay, redirect_forward_through_call, render_graph
import model_check
from openpi.full_graph_quant.int_sim import int_residual
from openpi.full_graph_quant.int_sim.calib import load_calib, obs_to

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="strict"); a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
log = logging.getLogger("layer_graphs_depth1")
out_dir = REPO_ROOT / "outputs" / "int16_graph_trace" / a.model / "depth1"
out_dir.mkdir(parents=True, exist_ok=True)

t0 = time.time(); _, model, _ = model_check.build(a.model, "cuda"); log.info("built in %.0fs", time.time() - t0)
model.eval(); pwe = model.paligemma_with_expert
for m in (pwe, pwe.paligemma.language_model, pwe.gemma_expert.model):
    redirect_forward_through_call(m)

targets = {
    "siglip_encoder_layer": pwe.paligemma.model.vision_tower.vision_model.encoder.layers[0],
    "siglip_vision_embeddings": pwe.paligemma.model.vision_tower.vision_model.embeddings,
    "vlm_decoder_layer_prefix": pwe.paligemma.model.language_model.layers[0],
    "expert_decoder_layer_denoise": pwe.gemma_expert.model.layers[0],
    "expert_attention": pwe.gemma_expert.model.layers[0].self_attn,
    "vlm_attention_prefix": pwe.paligemma.model.language_model.layers[0].self_attn,
}
captured = {}
def cap(k):
    def pre(mod, args, kwargs):
        if k not in captured:
            captured[k] = (tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args),
                           {kk: (v.detach().clone() if torch.is_tensor(v) else v) for kk, v in kwargs.items()})
    return pre
hs = [m.register_forward_pre_hook(cap(k), with_kwargs=True) for k, m in targets.items()]
obs = obs_to(load_calib(1)[0], "cuda"); torch.manual_seed(0)
noise = torch.randn(1, model.config.action_horizon, model.config.action_dim, device="cuda")
with torch.no_grad():
    model.sample_actions("cuda", obs, noise=noise, num_steps=8)
for h in hs: h.remove()

import inspect
from transformers.cache_utils import DynamicCache
def replay(name, key, depth, kind=None, counter=None):
    args, kwargs = captured[key]; mod = targets[key]
    params = [p for p in inspect.signature(mod.forward).parameters if p != "self"]
    kw = {**dict(zip(params, args)), **kwargs}
    if kw.get("past_key_value") is not None and kw.get("use_cache"):
        kw["past_key_value"] = DynamicCache()
    if kind: int_residual._KIND = kind
    if counter is not None: int_residual._COUNTERS[kind or "vis"] = counter
    info = render_graph(name, _Replay(mod), kw, out_dir, depth=depth, hide_module_functions=True, roll=False, graph_dir="TB")
    log.info("%s", info)

int_residual._COUNTERS["vis"] = 0;   replay("siglip_vision_embeddings_depth2", "siglip_vision_embeddings", 2)
int_residual._COUNTERS["vis"] = 1;   replay("siglip_encoder_layer_depth2", "siglip_encoder_layer", 2)
replay("vlm_decoder_layer_prefix_depth2", "vlm_decoder_layer_prefix", 2, kind="prefix", counter=0)
replay("expert_decoder_layer_denoise_depth2", "expert_decoder_layer_denoise", 2, kind="suffix", counter=0)
replay("expert_attention_depth2", "expert_attention", 2)
replay("vlm_attention_prefix_depth2", "vlm_attention_prefix", 2)
