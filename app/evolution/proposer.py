from __future__ import annotations
from typing import Dict, List, Tuple
from .. import config
from ..utils.logger import logger
from ..llm import propose_with_llm
from ..memory import get_last_run


def _apply_op(current: float, op: str, value: float) -> float:
    if op == "inc":
        return type(current)(current + value)
    if op == "mul":
        return type(current)(current * value)
    if op == "set":
        return type(value)(value)
    return current


def propose_updates(keywords: List[str]) -> Tuple[Dict, List[str]]:
    """
    Using EVOLVE_RULES from config.RAW_CFG, map keyword triggers to nested changes.
    Returns a (proposal_dict, hits) where proposal_dict matches config.yaml schema and hits are matched triggers.
    """
    rules = dict(config.EVOLVE_RULES or {})
    kw_text = " ".join(keywords).lower()
    hits: List[str] = []
    changes: Dict = {}

    def merge_change(path: List[str], op: str, value):
        # Build nested dict path and add a special op marker for manager to interpret.
        d = changes
        for p in path[:-1]:
            d = d.setdefault(p, {})
        leaf = path[-1]
        d.setdefault(leaf, {})
        d[leaf]["op"] = op
        if op in ("inc", "mul"):
            d[leaf]["by" if op == "inc" else "factor"] = value
        elif op == "set":
            d[leaf]["to"] = value

    # Match rules by substring in concatenated keywords
    for trigger, rule_changes in rules.items():
        if trigger.lower() in kw_text:
            hits.append(trigger)
            for section, section_changes in (rule_changes or {}).items():
                for key, spec in (section_changes or {}).items():
                    op = spec.get("op", "set")
                    if op == "inc":
                        merge_change([section, key], op, float(spec.get("by", 1)))
                    elif op == "mul":
                        merge_change([section, key], op, float(spec.get("by", 1)))
                    else:
                        merge_change([section, key], "set", spec.get("to"))

    # ARC-based steering: if enabled and last ARC accuracy below threshold, merge configured moves
    try:
        if bool(config.ARC_STEER_ENABLE):
            last = get_last_run() or {}
            obj = last.get("objective", {}) or {}
            # Prefer raw accuracy from metrics if present; else derive from A
            metrics = last.get("metrics", {}) or {}
            acc = None
            try:
                acc = float(((metrics.get("arc_eval", {}) or {}).get("accuracy", None)))
            except Exception:
                acc = None
            if acc is None:
                try:
                    A = float(obj.get("A", 0.0))
                    scale = float(getattr(config, "ARC_ACC_SCALE", 1.0) or 1.0)
                    acc = (A / scale) if scale != 0 else 0.0
                except Exception:
                    acc = 0.0
            thresh = float(getattr(config, "ARC_STEER_ACCURACY_THRESH", 0.0) or 0.0)
            if acc < thresh:
                moves = dict(getattr(config, "ARC_STEER_MOVES", {}) or {})
                if moves:
                    for section, section_changes in (moves or {}).items():
                        for key, spec in (section_changes or {}).items():
                            op = str(spec.get("op", "set"))
                            if op == "inc":
                                merge_change([section, key], op, float(spec.get("by", 1)))
                            elif op == "mul":
                                merge_change([section, key], op, float(spec.get("by", 1)))
                            else:
                                merge_change([section, key], "set", spec.get("to"))
                    hits.append("arc_steer")
                    logger.info(f"ARC steering applied (acc={acc:.4f} < {thresh:.4f})")
    except Exception as e:
        logger.warning(f"ARC steering skipped: {e}")

    # Optionally use LLM to enrich/replace
    llm_changes, llm_hits = propose_with_llm(keywords)
    if llm_changes:
        if config.LLM_MODE == "replace":
            changes = llm_changes
            hits = llm_hits or ["llm"]
        else:  # merge
            for section, sect in (llm_changes or {}).items():
                d = changes.setdefault(section, {})
                for key, spec in (sect or {}).items():
                    # LLM wins on conflicts to maximize impact
                    d[key] = spec
            hits = list(dict.fromkeys((hits or []) + (llm_hits or ["llm"])) )

    # Trim number of changes to EVOLVE_MAX_CHANGES
    if changes:
        max_changes = int(config.EVOLVE_MAX_CHANGES)
        # Keep insertion order
        trimmed: Dict = {}
        count = 0
        for section, section_dict in changes.items():
            for key, leaf in section_dict.items():
                if count >= max_changes:
                    break
                trimmed.setdefault(section, {})[key] = leaf
                count += 1
            if count >= max_changes:
                break
        changes = trimmed

    proposal = {"proposal": {"changes": changes, "hits": hits}}
    logger.info(f"Proposed {sum(len(v) for v in changes.values()) if changes else 0} changes from {len(hits)} hits")
    return proposal, hits

__all__ = ["propose_updates"]
