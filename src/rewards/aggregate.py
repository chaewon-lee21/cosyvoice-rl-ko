"""Gate + per-component normalisation + weighted sum (all weights come from `.env`).

    r_final = sum_c  w_c * norm_c(x_c)          (only enabled components)
    gate    : if CER > REWARD_CER_GATE_THRESHOLD then raw SIM := 0 (before normalisation)
    norm    : group_zscore -> (x - mean_group) / (std_group + eps)
              minmax      -> (x - min_group) / (max_group - min_group + eps)
              none        -> x
Groups are the GRPO rollout groups (consecutive `group_size` items share a prompt).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-6


@dataclass
class AggregateSpec:
    weights: dict[str, float]  # enabled components -> weight
    normalization: str  # group_zscore | minmax | none
    cer_gate_threshold: float | None
    group_size: int


def _normalize(values: np.ndarray, method: str, group_size: int) -> np.ndarray:
    if method == "none":
        return values.astype(np.float64)
    if len(values) % group_size != 0:
        raise ValueError(f"batch of {len(values)} is not a multiple of group_size={group_size}")
    g = values.reshape(-1, group_size).astype(np.float64)
    if method == "group_zscore":
        out = (g - g.mean(axis=1, keepdims=True)) / (g.std(axis=1, keepdims=True) + _EPS)
    elif method == "minmax":
        lo, hi = g.min(axis=1, keepdims=True), g.max(axis=1, keepdims=True)
        out = (g - lo) / (hi - lo + _EPS)
    else:
        raise ValueError(f"unknown normalization {method!r}")
    return out.reshape(-1)


def apply_gate(raw: dict[str, list[float]], cer_values: list[float] | None, threshold: float | None) -> tuple[dict[str, list[float]], list[bool]]:
    n = len(next(iter(raw.values())))
    gated = [False] * n
    if threshold is None or cer_values is None or "sim" not in raw:
        return raw, gated
    sim = list(raw["sim"])
    for i, cer in enumerate(cer_values):
        if cer > threshold:
            sim[i] = 0.0
            gated[i] = True
    out = dict(raw)
    out["sim"] = sim
    return out, gated


def aggregate(raw: dict[str, list[float]], spec: AggregateSpec, cer_values: list[float] | None = None):
    """Returns (final rewards, normalised components, gate flags)."""
    if not raw:
        raise ValueError("no reward components")
    gated_raw, gate_flags = apply_gate(raw, cer_values, spec.cer_gate_threshold)
    n = len(next(iter(gated_raw.values())))
    final = np.zeros(n, dtype=np.float64)
    normalized: dict[str, list[float]] = {}
    for name, weight in spec.weights.items():
        if name not in gated_raw:
            raise KeyError(f"component {name!r} enabled but not computed")
        norm = _normalize(np.asarray(gated_raw[name], dtype=np.float64), spec.normalization, spec.group_size)
        normalized[name] = [float(v) for v in norm]
        final += weight * norm
    return [float(v) for v in final], normalized, gate_flags
