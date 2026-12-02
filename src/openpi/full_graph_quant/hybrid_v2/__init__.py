"""``hybrid_v2``: the Phase-2 INT8/INT16 assignment.

Exactly ONE bit-width per module (no channel-level mixing — a per-channel mixed width
cannot map to one device kernel), static symmetric per-tensor scales on both sides.
INT16 ops use ``int_sim``'s int16 kernels; INT8 ops use ``int_sim``'s ``w8a8`` path with the
Phase-1 weight transform applied where it is expressible.

See ``HYBRID_ASSIGNMENT.md`` for the per-module table and its justifications.
"""

from __future__ import annotations
