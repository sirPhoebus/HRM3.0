from __future__ import annotations
from typing import Dict, Any, Optional
from . import config


def compute_objective(metrics: Dict[str, Any], weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """
    Compute multi-objective score J using global weights.
    Components (normalized):
    - B (quality): 1 / (final_loss + OBJ_EPS)
    - S (scale): avg seq_len_model / TRAIN_SEQ_LEN
    - F (throughput proxy): avg(seq_len_model) * TRAIN_BATCH_SIZE / F_NORM_DIV
    - A (ARC accuracy): arc_eval.accuracy * ARC_ACC_SCALE (0 if arc_eval missing)
    Returns dict with B, S, F, A, J.
    """
    steps = metrics.get("steps", []) or []
    if not steps:
        return {"B": 0.0, "S": 0.0, "F": 0.0, "A": 0.0, "J": 0.0}

    final_loss = float(steps[-1].get("loss", 0.0))
    avg_L = float(sum(s.get("seq_len_model", 0) for s in steps)) / max(len(steps), 1)
    T = float(config.TRAIN_SEQ_LEN)
    B = 1.0 / (final_loss + float(config.OBJ_EPS))
    S = (avg_L / T) if T > 0 else 0.0
    F = (avg_L * float(config.TRAIN_BATCH_SIZE)) / float(config.F_NORM_DIV)

    # ARC accuracy component
    arc_eval = metrics.get("arc_eval", {}) or {}
    A_raw = float(arc_eval.get("accuracy", 0.0))
    A = A_raw * float(config.ARC_ACC_SCALE)

    if weights is None:
        wB = float(config.W_B)
        wS = float(config.W_S)
        wF = float(config.W_F)
        wA = float(config.W_A)
    else:
        wB = float(weights.get("wB", config.W_B))
        wS = float(weights.get("wS", config.W_S))
        wF = float(weights.get("wF", config.W_F))
        wA = float(weights.get("wA", config.W_A))
    J = wB * B + wS * S + wF * F + wA * A
    return {"B": B, "S": S, "F": F, "A": A, "J": J}

__all__ = ["compute_objective"]
