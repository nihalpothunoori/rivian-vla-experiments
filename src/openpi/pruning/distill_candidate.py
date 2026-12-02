"""Heal one pruned candidate by teacher distillation (GPU subprocess), then save a
stock-loadable PyTorch checkpoint (model.safetensors + assets/).

Loss: pure distillation, no ground-truth term —
    L = L_logits + alpha * L_is,   alpha = (L_logits / L_is).detach()   (Minitron dynamic)
  L_logits: forward KL(teacher || student), tau=1.0, between next-token distributions from
            the frozen tied lm_head at VALID TEXT positions of the prefix.
  L_is:     FitNets hint loss — MSE between student and teacher block-output hidden states
            at every slot boundary from the (shallowest) merge base through the final
            post-norm state, over all valid prefix positions (image+text), through ONE
            shared learned linear projection (2048->2048, identity-init; discarded after
            training like the FitNets regressor).

Healing is prefix-only: the frozen action expert never runs (D15) — matching the VLM's
per-depth hidden states restores exactly the K/V stream the expert consumes at inference.

Trainable (D16): student Gemma VLM layers [min(base)..17] minus neutralized slots
(frozen to preserve their zeros), plus the hint projection. Everything else is shared
with the teacher by construction.

Memory binding sites on the 24 GB A10G are documented in common.py's module docstring;
the largest single consumers here are the AdamW moments for the trainable blocks and the
teacher+student Gemma stacks.
"""

import argparse
import json
import logging
import math
import os
import pathlib
import shutil
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # torch owns the GPU in this process
# defragment CUDA allocations (2.3 GB was lost to fragmentation in the first OOM, D31);
# must be set before torch's first CUDA allocation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import safetensors
import safetensors.torch
import torch
import torch.nn.functional as F
from torch import nn

from openpi.pruning import common, surgery


def parse_merges(spec: str) -> list[surgery.Merge]:
    merges = []
    for part in spec.split(","):
        base, removed = part.split(":")
        merges.append(surgery.Merge(base=int(base), removed=int(removed)))
    return merges


def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--merges", required=True, help='NEW merges to apply, e.g. "15:16" (base:removed)')
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-checkpoint", default=None,
                    help="iterative mode: start the student from this healed checkpoint's Gemma layers")
    ap.add_argument("--all-removed", default=None,
                    help="comma-separated FULL removed-slot set incl. the base checkpoint's (for invariants)")
    ap.add_argument("--fused-expert", action="store_true",
                    help="fused-pair mode (D36): expert layers at removed slots are neutralized and the "
                         "expert is healed via action-output KD on alternating steps")
    ap.add_argument("--vlm-cap", type=int, default=3, help="max fp32-trainable VLM blocks")
    ap.add_argument("--expert-cap", type=int, default=6, help="max fp32-trainable expert layers (fused mode)")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--end-lr", type=float, default=2e-6)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", default=None, help="extra fields (json) merged into candidate.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merges = parse_merges(args.merges)
    min_base = min(m.base for m in merges)
    removed = {m.removed for m in merges}  # NEW removals only (drives trainable/hint scope)
    all_removed = ({int(x) for x in args.all_removed.split(",")} if args.all_removed else set(removed))
    assert removed <= all_removed

    # ---------------- models -------------------------------------------------------------
    teacher = common.load_teacher(device)
    student = common.make_student(teacher, clone_expert=args.fused_expert)
    t_lm, s_lm = common.teacher_lm(teacher), common.student_lm(student)
    s_exp = common.expert_lm(student) if args.fused_expert else None
    if args.base_checkpoint:
        # iterative prune->heal->prune: student starts from the HEALED base candidate
        stacks = [("paligemma_with_expert.paligemma.model.language_model.layers.", s_lm.layers)]
        if args.fused_expert:
            stacks.append(("paligemma_with_expert.gemma_expert.model.layers.", s_exp.layers))
        with safetensors.safe_open(str(pathlib.Path(args.base_checkpoint) / "model.safetensors"),
                                   framework="pt") as f:
            keys = list(f.keys())
            for pfx, mod in stacks:
                healed = {k[len(pfx):]: f.get_tensor(k) for k in keys if k.startswith(pfx)}
                mod.load_state_dict(healed)
                mod.to(device)
        logging.info(f"student layers initialized from healed base {args.base_checkpoint}")
    surgery.apply_candidate(s_lm.layers, merges)
    if args.fused_expert:
        for r in sorted(all_removed):  # idempotent for old cuts already zeroed in the base
            surgery.neutralize_slot(s_exp.layers, r)

    # Trainable full blocks (D27): merge bases first, then the retained slot right after
    # each removed slot, then the final block, then fill upward from min_base — CAPPED at
    # 4 blocks. The cap is a 24 GB constraint: trainable blocks are held in fp32 (bf16
    # AdamW at lr<=2e-5 rounds ~80% of updates to zero — review finding), and fp32
    # params+grads+AdamW moments cost 16 bytes/param, so 4 blocks (~0.44B) = ~7 GB, the
    # single largest allocation after the two Gemma stacks.
    bases = sorted(m.base for m in merges)
    order = bases + [m.removed + 1 for m in merges if m.removed + 1 < common.NUM_LAYERS
                     and m.removed + 1 not in all_removed]
    order += [common.NUM_LAYERS - 1]
    order += [i for i in range(min_base, common.NUM_LAYERS) if i not in all_removed]
    trainable_idx = []
    for i in order:
        if i not in trainable_idx and i not in all_removed:
            trainable_idx.append(i)
        if len(trainable_idx) >= args.vlm_cap:  # cap'd after OOM at first opt.step (D31)
            break
    trainable_idx = sorted(trainable_idx)

    params = []
    for i in trainable_idx:
        s_lm.layers[i].to(torch.float32)  # fp32 masters; forward runs under bf16 autocast
        s_lm.layers[i].requires_grad_(True)
        params += list(s_lm.layers[i].parameters())
    # Neutralized slots stay frozen EXCEPT k_proj/v_proj (review finding: the frozen action
    # expert attends per-depth prefix K/V; the neutralized slot's input hidden is now the
    # merged block's output, so its k/v must adapt to keep producing the K/V stream the
    # expert was trained against). o_proj/down_proj stay zero (identity on the VLM stream).
    kv_params = []
    for r in sorted(all_removed):  # old collapsed slots keep adapting their k/v too
        for name in ("k_proj", "v_proj"):
            mod = getattr(s_lm.layers[r].self_attn, name)
            mod.to(torch.float32)
            mod.weight.requires_grad_(True)
            kv_params.append(mod.weight)
    # fused-pair mode: expert layers around the cut(s) + the deepest two train in fp32,
    # healed by the action-KD term (D36); neutralized expert slots stay frozen (zeros).
    exp_params, exp_trainable_idx = [], []
    if args.fused_expert:
        exp_order = []
        for m in merges:
            exp_order += [m.removed - 1, m.removed + 1]
        exp_order += [common.NUM_LAYERS - 1, common.NUM_LAYERS - 2]
        exp_order += [i for i in range(min_base, common.NUM_LAYERS)]
        for i in exp_order:
            if 0 <= i < common.NUM_LAYERS and i not in exp_trainable_idx and i not in all_removed:
                exp_trainable_idx.append(i)
            if len(exp_trainable_idx) >= args.expert_cap:
                break
        exp_trainable_idx = sorted(exp_trainable_idx)
        for i in exp_trainable_idx:
            s_exp.layers[i].to(torch.float32)
            s_exp.layers[i].requires_grad_(True)
            exp_params += list(s_exp.layers[i].parameters())
        logging.info(f"expert trainable layers={exp_trainable_idx} "
                     f"({sum(p.numel() for p in exp_params) / 1e6:.0f}M params)")
    # FitNets regressor r(.): identity-init shared linear, fp32 (small; discarded at the end)
    proj = nn.Linear(2048, 2048, bias=True, dtype=torch.float32, device=device)
    with torch.no_grad():
        proj.weight.copy_(torch.eye(2048))
        proj.bias.zero_()
    n_train = sum(p.numel() for p in params + kv_params)
    logging.info(
        f"trainable blocks={trainable_idx} +kv@{sorted(removed)} ({n_train / 1e6:.0f}M params) "
        f"removed={sorted(removed)}"
    )

    # student LM in train mode with per-layer gradient checkpointing (frozen trunk modules
    # it shares with the teacher have no dropout/BN, so their .training flag is inert)
    s_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    s_lm.train()
    if args.fused_expert:
        # the fused path in gemma_pytorch checkpoints per layer when the expert's
        # gradient_checkpointing attr AND the pwe module's training flag are set
        s_exp.gradient_checkpointing = True
        student.paligemma_with_expert.train()

    # foreach=False: multi-tensor Adam allocates a moments-sized transient (_foreach_sqrt
    # was the exact OOM site, D31); per-tensor ops trade a slightly slower step for ~2.6 GB
    # less peak memory.
    opt = torch.optim.AdamW(
        [{"params": params}, {"params": kv_params}, {"params": exp_params},
         {"params": proj.parameters()}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, foreach=False,
    )
    all_trainable = params + kv_params + exp_params + list(proj.parameters())

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.end_lr + (args.lr - args.end_lr) * 0.5 * (1 + math.cos(math.pi * t))

    # Hint boundaries (LaCo-collapse-consistent target mapping): student boundary after
    # slot s is hs[s+1]; hs[18] is the post-final-norm state. Boundaries after a merge
    # BASE are SKIPPED: the base's output passes unchanged through the neutralized slot,
    # and its collapse target is the teacher's post-REMOVED state — which is exactly the
    # kept boundary at index removed+1. Including the base boundary would pull the merged
    # block toward the AVERAGE of teacher post-base and post-removed states.
    # bases of ALL collapses (old merges are (r-1, r) by C=2 construction): their boundary
    # targets are the post-removed teacher states, covered by the next kept boundary.
    base_set = {m.base for m in merges} | {r - 1 for r in (all_removed - removed)}
    hint_idx = [s + 1 for s in range(min_base, common.NUM_LAYERS) if s not in base_set]
    # K/V interface slots: every slot whose k/v output the frozen expert consumes and whose
    # weights or input distribution we moved — trainable blocks + all neutralized slots.
    kv_slots = sorted(set(trainable_idx) | all_removed)

    def kv_out(lm, s, hidden):
        """k/v projections of slot s applied to its input boundary state."""
        ln = lm.layers[s].input_layernorm(hidden, None)[0]
        attn = lm.layers[s].self_attn
        return attn.k_proj(ln), attn.v_proj(ln)

    loader = iter(common.make_data_loader(args.batch_size, shuffle=True, seed=args.seed))
    metrics_path = out_dir / "distill_metrics.jsonl"
    t0 = time.monotonic()
    steps_done = 0
    first_log = last_log = None

    for step in range(args.steps):
        if (time.monotonic() - t0) / 60.0 > args.max_minutes:
            logging.warning(f"time budget {args.max_minutes} min reached at step {step}; stopping early")
            break
        observation, actions = next(loader)
        observation = common.obs_to(observation, device)
        prefix = common.prepare_prefix(teacher, observation)  # frozen trunk: computed ONCE, reused by both
        pm = prefix["pad_masks"]

        if args.fused_expert and step % 2 == 1:
            # ---- action-KD step (D36): full fused pass, teacher-vs-student velocities ----
            actions = actions.to(device).to(torch.float32)
            noise = torch.randn_like(actions)
            t_scalar = teacher.sample_time(actions.shape[0], device)
            x_t = t_scalar[:, None, None] * noise + (1 - t_scalar[:, None, None]) * actions
            fused = common.prepare_fused(teacher, prefix, x_t, t_scalar)
            with torch.no_grad():
                t_pref, t_v = common.fused_forward(teacher, prefix, fused)
                t_logits = common.logits_for(teacher, common.text_rows(t_pref, prefix))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_pref, s_v = common.fused_forward(student, prefix, fused)
            s_logits = common.logits_for(student, common.text_rows(s_pref, prefix))
            l_logits = common.forward_kl(t_logits, s_logits, tau=args.tau)
            l_action = F.mse_loss(s_v, t_v)
            beta = (l_logits / l_action.clamp_min(1e-8)).detach().clamp(max=100.0)
            loss = l_logits + beta * l_action
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, args.clip)
            opt.step()
            steps_done = step + 1
            if step % 20 == 1 or step == args.steps - 1:
                rec = {"step": step, "mode": "action", "loss": float(loss),
                       "l_logits": float(l_logits), "l_action": float(l_action),
                       "beta": float(beta), "lr": lr_at(step),
                       "cuda_gb": torch.cuda.max_memory_allocated() / 1e9,
                       "min": (time.monotonic() - t0) / 60.0}
                first_log = first_log or rec
                last_log = rec
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                logging.info(f"step {step}: {rec}")
            continue

        with torch.no_grad():
            t_out = common.lm_forward(t_lm, prefix, output_hidden_states=True)
            t_logits = common.logits_for(teacher, common.text_rows(t_out.last_hidden_state, prefix))
            t_hints = [t_out.hidden_states[j][pm].float() for j in hint_idx]
            # teacher K/V targets: the PRISTINE per-depth projections the expert was
            # trained against, applied to the teacher's own boundary states.
            t_kv = {}
            for s in kv_slots:
                k, v = kv_out(t_lm, s, t_out.hidden_states[s])
                t_kv[s] = (k[pm].float(), v[pm].float())

        # student forward under bf16 autocast (trainable blocks hold fp32 masters)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s_out = common.lm_forward(s_lm, prefix, output_hidden_states=True)
        s_logits = common.logits_for(student, common.text_rows(s_out.last_hidden_state, prefix))
        l_logits = common.forward_kl(t_logits, s_logits, tau=args.tau)

        l_is = torch.stack([
            F.mse_loss(proj(s_out.hidden_states[j][pm].float()), t)
            for j, t in zip(hint_idx, t_hints, strict=True)
        ]).mean()

        kv_terms = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for s in kv_slots:
                k, v = kv_out(s_lm, s, s_out.hidden_states[s])
                kv_terms.append(F.mse_loss(k[pm].float(), t_kv[s][0])
                                + F.mse_loss(v[pm].float(), t_kv[s][1]))
        l_kv = torch.stack(kv_terms).mean()

        l_int = l_is + l_kv  # combined intermediate-state loss (Minitron single alpha)
        alpha = (l_logits / l_int.clamp_min(1e-8)).detach().clamp(max=100.0)
        loss = l_logits + alpha * l_int

        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, args.clip)
        opt.step()
        steps_done = step + 1

        if step % 20 == 0 or step == args.steps - 1:
            rec = {
                "step": step,
                "loss": float(loss),
                "l_logits": float(l_logits),
                "l_is": float(l_is),
                "l_kv": float(l_kv),
                "alpha": float(alpha),
                "lr": lr_at(step),
                "cuda_gb": torch.cuda.max_memory_allocated() / 1e9,
                "min": (time.monotonic() - t0) / 60.0,
            }
            first_log = first_log or rec
            last_log = rec
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            logging.info(f"step {step}: {rec}")

    # ---------------- back to serving numerics + invariants ------------------------------
    s_lm.eval()
    s_lm.gradient_checkpointing_disable()
    # fp32 masters -> bf16 weights with fp32 norms (identical convention to the teacher file)
    for i in trainable_idx:
        s_lm.layers[i].to(torch.bfloat16)
        s_lm.layers[i].input_layernorm.to(torch.float32)
        s_lm.layers[i].post_attention_layernorm.to(torch.float32)
    for r in sorted(all_removed):
        s_lm.layers[r].self_attn.k_proj.to(torch.bfloat16)
        s_lm.layers[r].self_attn.v_proj.to(torch.bfloat16)
    if args.fused_expert:
        student.paligemma_with_expert.eval()
        s_exp.gradient_checkpointing = False
        for i in exp_trainable_idx:
            s_exp.layers[i].to(torch.bfloat16)
            s_exp.layers[i].input_layernorm.to(torch.float32)
            s_exp.layers[i].post_attention_layernorm.to(torch.float32)
    invariant_merges = merges + [surgery.Merge(base=r - 1, removed=r) for r in sorted(all_removed - removed)]
    surgery.check_invariants(student, teacher, invariant_merges,
                             expert_removed=sorted(all_removed) if args.fused_expert else ())

    del opt, params, kv_params, all_trainable, proj, loader
    torch.cuda.empty_cache()
    student.to("cpu")  # moves shared trunk (and thus teacher) too — training is over
    ckpt_dir = out_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # atomic: write tmp, VALIDATE tmp, then rename into place; candidate.json (the resume
    # completion marker read by run_pipeline) is written last.
    tmp_path = ckpt_dir / "model.safetensors.tmp"
    final_path = ckpt_dir / "model.safetensors"
    safetensors.torch.save_model(student, str(tmp_path))

    with safetensors.safe_open(str(tmp_path), framework="pt") as f_s, \
         safetensors.safe_open(str(common.TEACHER_PT / "model.safetensors"), framework="pt") as f_t:
        s_keys, t_keys = set(f_s.keys()), set(f_t.keys())
        assert s_keys == t_keys, f"key mismatch: only_student={s_keys - t_keys} only_teacher={t_keys - s_keys}"
        for k in s_keys:
            assert f_s.get_slice(k).get_shape() == f_t.get_slice(k).get_shape(), f"shape mismatch {k}"
        for r in sorted(all_removed):
            for name in surgery.NEUTRALIZE_MATRICES:
                key = f"paligemma_with_expert.paligemma.model.language_model.layers.{r}.{name}"
                assert float(f_s.get_tensor(key).abs().max()) == 0.0, f"{key} not zero in saved file"
                if args.fused_expert:
                    ekey = f"paligemma_with_expert.gemma_expert.model.layers.{r}.{name}"
                    assert float(f_s.get_tensor(ekey).abs().max()) == 0.0, f"{ekey} not zero in saved file"
    os.replace(tmp_path, final_path)

    assets_dst = ckpt_dir / "assets"
    if not assets_dst.exists():
        shutil.copytree(common.TEACHER_JAX / "assets", assets_dst)
    shutil.copy(common.TEACHER_PT / "config.json", ckpt_dir / "config.json")

    manifest = {
        "merges": [vars(m) for m in merges],
        "removed": sorted(all_removed),
        "removed_new": sorted(removed),
        "base_checkpoint": args.base_checkpoint,
        "fused_expert": args.fused_expert,
        "expert_trainable_layers": exp_trainable_idx,
        "distill": {
            "steps_requested": args.steps,
            "steps_done": steps_done,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "tau": args.tau,
            "warmup": args.warmup,
            "trainable_layers": trainable_idx,
            "kv_slots": kv_slots,
            "hint_boundaries": hint_idx,
            "loss_first": first_log,
            "loss_last": last_log,
            "wall_min": (time.monotonic() - t0) / 60.0,
        },
    }
    if args.manifest:
        manifest.update(json.loads(args.manifest))
    # candidate.json is the completion marker run_pipeline resumes on — write it last, atomically
    mtmp = out_dir / "candidate.json.tmp"
    mtmp.write_text(json.dumps(manifest, indent=2))
    os.replace(mtmp, out_dir / "candidate.json")
    print(f"DISTILL_DONE steps={steps_done} out={ckpt_dir}")


if __name__ == "__main__":
    main()
