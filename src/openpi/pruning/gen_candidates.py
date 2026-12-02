"""LaCo candidate generation: pointer loop over a T grid (GPU subprocess).

Round-1 defaults: C=2, I=2, L=10, H=17, max_removed=2, gate = final-hidden
cosine vs the ORIGINAL teacher on the fixed calibration set.

Round-2 extensions (user-approved protocol amendments, DECISIONS.md D34):
  --l-min / --i-spacing / --max-removable   widen the window shallow (redundancy lives in
        blocks 2..12 per the BI table + round-1 evals), allow contiguous pairs (I=1).
  --gate action     gate on teacher-vs-candidate ACTION-OUTPUT cosine (fixed noise +
        timesteps through the frozen expert) — round 1 proved final-hidden cosine misses
        capability cliffs (gate 0.837 -> 68% success).
  --base-checkpoint / --exclude-slots       iterative pruning: run the pointer loop on a
        HEALED candidate (M* = healed student), gate still vs the ORIGINAL teacher.

Both gates are always computed; --gate picks which one drives accept/reject.

Usage:
  python -m openpi.pruning.gen_candidates --t-grid 0.92,0.90 --out out.json
  python -m openpi.pruning.gen_candidates --t-grid 0.98,0.96,0.94 --gate action \
      --l-min 2 --i-spacing 1 --max-removable 12 --out out.json \
      [--base-checkpoint outputs/candidates/R11/checkpoint --exclude-slots 11]
"""

import argparse
import json
import logging
import os
import pathlib

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # torch owns the GPU in this process

import torch
import torch.nn.functional as F

from openpi.pruning import common, surgery

MAX_REMOVED = 2
NUM_DENOISE_STEPS = 10


def candidate_id(removed: set[int]) -> str:
    return "R" + "-".join(str(i) for i in sorted(removed))


@torch.no_grad()
def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-grid", required=True, help="comma-separated similarity thresholds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", choices=["hidden", "action"], default="hidden")
    ap.add_argument("--l-min", type=int, default=10, help="shallowest merge base")
    ap.add_argument("--i-spacing", type=int, default=2, help="min pointer jump after accept")
    ap.add_argument("--max-removable", type=int, default=16, help="deepest removable block")
    ap.add_argument("--base-checkpoint", default=None,
                    help="healed candidate checkpoint to prune FROM (iterative mode)")
    ap.add_argument("--exclude-slots", default="",
                    help="comma-separated slots already removed/merged in the base checkpoint")
    ap.add_argument("--fused-expert", action="store_true",
                    help="fused-pair mode (D36): each merge ALSO neutralizes the action "
                         "expert's corresponding layer")
    ap.add_argument("--max-removed", type=int, default=MAX_REMOVED,
                    help="total removal budget incl. --exclude-slots (round 3: 5, D37)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t_grid = [float(x) for x in args.t_grid.split(",")]
    exclude = {int(x) for x in args.exclude_slots.split(",") if x.strip()}
    pointer_start = min(common.NUM_LAYERS - 2, args.max_removable - 1)  # base of deepest allowed removal

    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch  # class fn for uncompiled sample_actions

    teacher = common.load_teacher(args.device)
    calib = [common.obs_to(b, args.device) for b in common.build_calibration_set()]
    prefixes = [common.prepare_prefix(teacher, b) for b in calib]
    t_lm = common.teacher_lm(teacher)

    # -- teacher references: final hiddens, BI table, PPL, and fixed-noise action chunks --
    finals, bi_num, bi_cnt = [], torch.zeros(common.NUM_LAYERS), 0
    for p in prefixes:
        out = common.lm_forward(t_lm, p, output_hidden_states=True)
        finals.append(out.last_hidden_state)
        hs, valid = out.hidden_states, p["pad_masks"]
        for i in range(common.NUM_LAYERS):
            bi_num[i] += (1.0 - F.cosine_similarity(hs[i][valid].float(), hs[i + 1][valid].float(), dim=-1)).sum().item()
        bi_cnt += int(valid.sum())
    bi = (bi_num / bi_cnt).tolist()
    teacher_ppl = sum(common.text_ppl(teacher, t_lm, p) for p in prefixes) / len(prefixes)

    gen = torch.Generator(device="cpu").manual_seed(1234)
    noises = [
        torch.randn((b.state.shape[0], teacher.config.action_horizon, teacher.config.action_dim),
                    generator=gen).to(args.device)
        for b in calib
    ]

    def action_chunks(model):
        return [PI0Pytorch.sample_actions(model, args.device, b, noise=n, num_steps=NUM_DENOISE_STEPS)
                for b, n in zip(calib, noises, strict=True)]

    t_actions = action_chunks(teacher)

    # -- working student: teacher clone, optionally re-based on a healed checkpoint --------
    student = common.make_student(teacher, clone_expert=args.fused_expert)
    s_lm = common.student_lm(student)
    s_exp = common.expert_lm(student)
    if args.base_checkpoint:
        import safetensors

        stacks = [("paligemma_with_expert.paligemma.model.language_model.layers.", s_lm.layers)]
        if args.fused_expert:
            stacks.append(("paligemma_with_expert.gemma_expert.model.layers.", s_exp.layers))
        with safetensors.safe_open(str(pathlib.Path(args.base_checkpoint) / "model.safetensors"),
                                   framework="pt") as f:
            keys = list(f.keys())
            for pfx, mod in stacks:
                healed = {k[len(pfx):]: f.get_tensor(k) for k in keys if k.startswith(pfx)}
                mod.load_state_dict(healed)
                mod.to(args.device)
        logging.info(f"iterative mode: layers loaded from {args.base_checkpoint}, excluding slots {exclude}")
    pristine = {k: v.detach().clone() for k, v in s_lm.layers.state_dict().items()}
    pristine_exp = ({k: v.detach().clone() for k, v in s_exp.layers.state_dict().items()}
                    if args.fused_expert else None)

    def reset_layers():
        s_lm.layers.load_state_dict(pristine)
        if pristine_exp is not None:
            s_exp.layers.load_state_dict(pristine_exp)

    def hidden_sim() -> float:
        sims = []
        for p, t_final in zip(prefixes, finals, strict=True):
            s_final = common.lm_forward(s_lm, p).last_hidden_state
            sims.append(common.gate_similarity(t_final, s_final, p["pad_masks"]))
        return sum(sims) / len(sims)

    def action_sim() -> float:
        sims = []
        for t_a, s_a in zip(t_actions, action_chunks(student), strict=True):
            for i in range(t_a.shape[0]):
                sims.append(F.cosine_similarity(t_a[i].flatten().float().unsqueeze(0),
                                                s_a[i].flatten().float().unsqueeze(0)).item())
        return sum(sims) / len(sims)

    gate_fn = action_sim if args.gate == "action" else hidden_sim

    results = {"t_grid": t_grid, "gate_metric": args.gate, "l_min": args.l_min,
               "i_spacing": args.i_spacing, "max_removable": args.max_removable,
               "max_removed": args.max_removed,
               "base_checkpoint": args.base_checkpoint, "exclude_slots": sorted(exclude),
               "teacher_ppl": teacher_ppl, "bi": bi, "per_t": {}, "candidates": {}}
    budget = args.max_removed - len(exclude)

    for T in t_grid:
        reset_layers()
        merges, trace = [], []
        l = pointer_start
        while l >= args.l_min and len(merges) < budget:
            if l in exclude or (l + 1) in exclude:  # never touch already-collapsed slots
                l -= 1
                continue
            m = surgery.Merge(base=l, removed=l + 1)
            snap = surgery.snapshot(s_lm.layers, [m.base, m.removed])
            snap_exp = surgery.snapshot(s_exp.layers, [m.removed]) if args.fused_expert else None
            surgery.apply_merge(s_lm.layers, m)
            if args.fused_expert:
                surgery.neutralize_slot(s_exp.layers, m.removed)
            sim = gate_fn()
            if sim > T:
                merges.append(m)
                trace.append({"base": l, "removed": l + 1, "sim": sim, "accepted": True})
                l -= args.i_spacing
            else:
                surgery.restore(s_lm.layers, snap)
                if snap_exp is not None:
                    surgery.restore(s_exp.layers, snap_exp)
                trace.append({"base": l, "removed": l + 1, "sim": sim, "accepted": False})
                l -= 1

        entry = {"T": T, "trace": trace, "merges": [vars(m) for m in merges]}
        if merges:
            entry["final_sim"] = gate_fn()
            entry["final_hidden_sim"] = hidden_sim()  # always logged as diagnostic
            entry["ppl"] = sum(common.text_ppl(student, s_lm, p) for p in prefixes) / len(prefixes)
            entry["ppl_flagged"] = bool(entry["ppl"] > 1.5 * teacher_ppl)
            removed_new = {m.removed for m in merges}
            cid = ("F" if args.fused_expert else "") + candidate_id(exclude | removed_new)
            if cid not in results["candidates"]:
                results["candidates"][cid] = {
                    "id": cid,
                    "T": T,
                    "gate_metric": args.gate,
                    "fused_expert": args.fused_expert,
                    "merges": [vars(m) for m in merges],
                    "removed": sorted(exclude | removed_new),
                    "removed_new": sorted(removed_new),
                    "base_checkpoint": args.base_checkpoint,
                    "gate_sim": entry["final_sim"],
                    "hidden_sim": entry["final_hidden_sim"],
                    "ppl": entry["ppl"],
                    "ppl_teacher": teacher_ppl,
                    "ppl_flagged": entry["ppl_flagged"],
                }
        results["per_t"][str(T)] = entry
        logging.info(f"T={T}: merges={entry['merges']} sim={entry.get('final_sim')} ppl={entry.get('ppl')}")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"CANDIDATES_DONE n={len(results['candidates'])} -> {out}")


if __name__ == "__main__":
    main()
