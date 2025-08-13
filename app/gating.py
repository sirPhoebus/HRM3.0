from __future__ import annotations
from typing import List, Optional, Dict, Any
from . import config
from .utils.logger import logger


def should_apply_proposal(hits: List[str], prev_objective: Optional[float] = None, last_run: Optional[Dict[str, Any]] = None) -> bool:
    """
    Decide whether to apply a proposal using global gating config.
    - If GATE_ENABLE is False: fall back to EVOLVE_ALWAYS_ACCEPT & hits check.
    - If enabled: require at least GATE_MIN_HITS hits.
    - If GATE_REQUIRE_IMPROVEMENT and prev_objective is provided, only proceed if it's >= last best.
      (This is a placeholder hook; improvement logic will be extended once trainer agent histories are richer.)
    """
    min_hits = int(config.GATE_MIN_HITS)
    has_hits = len(hits or []) >= min_hits

    if not bool(config.GATE_ENABLE):
        return bool(config.EVOLVE_ALWAYS_ACCEPT) and has_hits

    if not has_hits:
        logger.info(f"Gating: blocked due to insufficient hits ({len(hits)} < {min_hits})")
        return False

    if bool(config.GATE_REQUIRE_IMPROVEMENT):
        try:
            # If last_run exists with objective, require prev_objective >= last
            if prev_objective is not None and last_run is not None:
                last_obj = float(last_run.get("objective", {}).get("J", 0.0))
                if prev_objective + float(config.OBJ_EPS) < last_obj:
                    logger.info(f"Gating: blocked due to no improvement (prev {prev_objective:.6f} < last {last_obj:.6f})")
                    return False
        except Exception:
            # If comparison fails, do not block
            pass

    logger.info("Gating: accepted proposal")
    return True

__all__ = ["should_apply_proposal"]
