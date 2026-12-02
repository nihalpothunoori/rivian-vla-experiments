"""Calibration loading for the int_sim graph family.

Mirrors ``int8.calib`` for the int_sim / perchannel side: one named file, no fallback,
provenance logged. Both point at the same LIBERO-40 pool since 2026-09-08, so the two
families no longer differ in calibration data.

Lived in ``m6_sanity`` until it became the calibration entry point for the whole repo,
named after a retired milestone.
"""

from __future__ import annotations

import logging

import torch

LOGGER = logging.getLogger("full_graph_quant.int_sim.calib")
from openpi.repo_paths import REPO  # repo root; override with $OPENPI_ROOT

# Every int_sim / perchannel model calibrates from this file, and ReSpin fuses a rotation
# derived from it into the weights -- so the calibration file is part of the model, not a
# build detail. Pass ``path`` to choose deliberately; missing is an error, never a fallback.
#
# This is the same file ``int8.calib.load_calib_64`` uses, so every model family now
# calibrates from one pool and cross-family comparisons are no longer confounded by it. It
# It replaced rollout_calib.pt (LIBERO-10) after a 4-arm A/B: corr against the FP teacher was
# 0.999842 on this pool vs 0.999824 on LIBERO-10, at a seed-to-seed noise floor of 8.6e-6 --
# i.e. no penalty, not an improvement. That measured corr only; LIBERO-90 was not re-run, so
# the published 27.2% describes a rollout_calib build.
CALIB_PATH = REPO / "outputs/calibration_64_v2.pt"
CALIB_POOL = "LIBERO-40 (spatial+object+goal+libero_10; 30 unique tasks, 64 samples)"


def obs_to(obs, device: str):
    """Move every tensor in an Observation to device, leaving non-tensors alone."""
    import jax

    return jax.tree.map(lambda x: x.to(device) if isinstance(x, torch.Tensor) else x, obs)


def load_calib(n: int, *, path=CALIB_PATH):
    """Load n single-sample observations from the calibration set.
    
    path is explicit and missing is an error -- there is no fallback, because every scale and
    the ReSpin rotation are derived from this file, so a silent substitution changes the model.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"calibration set missing: {path}. Every scale and the ReSpin rotation come from "
            f"it, so there is no safe default to fall back to."
        )
    LOGGER.info(
        "calibration: %s",
        {"calib_file": str(path), "calib_n_requested": n, "calib_pool": CALIB_POOL},
    )
    data = torch.load(path, map_location="cpu", weights_only=False)
    # Only already-unbatched files can be sliced directly. rollout_calib.pt is 128
    # single-sample observations; calibration_64_v2.pt is 8 observations of batch 8 and
    # must go through the flattening loop, or callers get 8 batch-8 observations against
    # batch-1 noise.
    if isinstance(data, list) and data and hasattr(data[0], "state") and data[0].state.shape[0] == 1:
        return data[:n]
    flat = []
    import jax

    for obs in data:
        for i in range(obs.state.shape[0]):
            if len(flat) >= n:
                break
            flat.append(jax.tree.map(lambda x, idx=i: x[idx : idx + 1] if isinstance(x, torch.Tensor) else x, obs))
        if len(flat) >= n:
            break
    return flat
