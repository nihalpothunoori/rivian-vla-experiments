"""LaCo RDSC layer collapse on the Gemma-2B VLM decoder stack — slot-preserving form.

RDSC (LaCo Eq. 1), merging layers l+1..l+m INTO base layer l:
    theta*_l = theta_l + sum_{k=1..m} (theta_{l+k} - theta_l)
applied identically to the 7 weight matrices of a block (q/k/v/o_proj, gate/up/down_proj);
the base layer's RMSNorm scales are KEPT, not merged (per the official LaCo code).
With C=2 (this run's fixed hyperparameter) m=1 and the sum telescopes to
theta*_l = theta_{l+1} — implemented in the general form anyway.

IMPORTANT vs the official LaCo notebook: its in-place merge `A.add_(B - A)` telescopes to
plain layer-dropping (repo issues #4/#5). We compute Eq. 1 against a snapshot of the base
weights taken BEFORE mutation.

Slot preservation (DECISIONS.md D5): the VLM and the frozen 18-layer action expert are
depth-locked by the fused attention, so the merged-away block is NOT deleted; it is
NEUTRALIZED in place by zeroing `self_attn.o_proj.weight` and `mlp.down_proj.weight` —
its residual contributions become exactly zero (the VLM stream passes through unchanged)
while its k/v projections keep serving the action expert's joint attention at that depth.
Every state_dict key/shape stays identical -> the checkpoint loads into the stock model.
"""

import dataclasses

import torch

MERGE_MATRICES = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
NEUTRALIZE_MATRICES = ("self_attn.o_proj.weight", "mlp.down_proj.weight")


@dataclasses.dataclass(frozen=True)
class Merge:
    """One RDSC collapse: layers base+1..base+m merged into base."""
    base: int          # retained layer l (absorbs the following block)
    removed: int       # neutralized layer l+1 (with C=2 always base+1)


def _tensor(layers, idx: int, name: str) -> torch.Tensor:
    mod = layers[idx]
    for part in name.split(".")[:-1]:
        mod = getattr(mod, part)
    return getattr(mod, name.split(".")[-1])


def snapshot(layers, idxs) -> dict:
    """CPU copies of every tensor that apply_merge would touch for these layer indices."""
    return {
        (i, name): _tensor(layers, i, name).detach().to("cpu", copy=True)
        for i in idxs
        for name in MERGE_MATRICES
    }


def restore(layers, snap: dict) -> None:
    """Undo apply_candidate from the saved snapshot."""
    with torch.no_grad():
        for (i, name), saved in snap.items():
            _tensor(layers, i, name).data.copy_(saved)


@torch.no_grad()
def apply_merge(layers, merge: Merge) -> None:
    """RDSC-merge `removed` into `base`, then neutralize `removed`, in place."""
    assert merge.removed == merge.base + 1, "C=2 collapse folds the immediately-following block"
    for name in MERGE_MATRICES:
        base_w = _tensor(layers, merge.base, name)
        removed_w = _tensor(layers, merge.removed, name)
        base_orig = base_w.detach().clone()  # Eq. 1 baseline — NOT the mutating tensor
        base_w.data.copy_(base_orig + (removed_w.data - base_orig))
    for name in NEUTRALIZE_MATRICES:
        _tensor(layers, merge.removed, name).data.zero_()


def apply_candidate(layers, merges: list[Merge]) -> None:
    """Apply a candidate's merges to the VLM stack, neutralizing merged blocks in place.
    
    Merged blocks are NOT deleted -- the VLM and the frozen action expert are depth-locked
    by the fused attention, so the block stays and its residual contribution is zeroed.
    """
    for m in merges:
        apply_merge(layers, m)


@torch.no_grad()
def neutralize_slot(layers, slot: int) -> None:
    """Zero a layer's residual contributions (o_proj + down_proj) — used for the ACTION
    EXPERT side of a fused-pair removal (validated cold at parity by the R11-XPERT11
    ablation, D35): no weight merge, the corresponding expert layer simply goes inert."""
    for name in NEUTRALIZE_MATRICES:
        _tensor(layers, slot, name).data.zero_()


@torch.no_grad()
def check_invariants(student, teacher, merges: list[Merge], *, expert_removed=()) -> None:
    """Hard guarantees before a candidate checkpoint is allowed to exist.

    expert_removed non-empty => fused-pair mode (D36): the student owns its expert LAYERS
    (values may differ from the teacher), but SigLIP, embedder/lm_head, projections, and
    every expert NON-layer tensor must still be the teacher's own tensor objects.
    """
    t_sd = teacher.state_dict()
    s_sd = student.state_dict()
    assert list(t_sd.keys()) == list(s_sd.keys()), "state_dict keys changed"
    for k in t_sd:
        assert t_sd[k].shape == s_sd[k].shape, f"shape changed: {k}"
    mutable = [".paligemma.model.language_model.layers."]
    if expert_removed:
        mutable.append(".gemma_expert.model.layers.")
    for k, v in s_sd.items():
        if not any(m in k for m in mutable):
            assert v.data_ptr() == t_sd[k].data_ptr(), f"protected tensor was copied/modified: {k}"
    # neutralized slots really are inert — both streams
    vlm_layers = student.paligemma_with_expert.paligemma.model.language_model.layers
    for m in merges:
        for name in NEUTRALIZE_MATRICES:
            assert float(_tensor(vlm_layers, m.removed, name).abs().max()) == 0.0, (
                f"VLM layer {m.removed} {name} not zeroed"
            )
    exp_layers = student.paligemma_with_expert.gemma_expert.model.layers
    for r in expert_removed:
        for name in NEUTRALIZE_MATRICES:
            assert float(_tensor(exp_layers, r, name).abs().max()) == 0.0, (
                f"expert layer {r} {name} not zeroed"
            )
