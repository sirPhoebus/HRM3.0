from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple
import time
import yaml
from .. import config
from ..utils.logger import logger


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def save_proposal(proposal: Dict) -> Path:
    fname = f"proposal_{config.RUN_ID}_{_timestamp()}.yaml"
    path = Path(config.PROPOSALS_DIR) / fname
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(proposal, f, sort_keys=False)
    logger.info(f"Saved proposal -> {path}")
    return path


def _apply_leaf(current_value, spec: Dict):
    op = spec.get("op", "set")
    if op == "inc":
        by = spec.get("by", 1)
        try:
            return type(current_value)(current_value + by)
        except Exception:
            return current_value
    if op == "mul":
        factor = spec.get("factor", 1)
        try:
            return type(current_value)(current_value * factor)
        except Exception:
            return current_value
    if op == "set":
        return spec.get("to", current_value)
    return current_value


def _ensure(base: Dict, key: str, default):
    if key not in base or base.get(key) is None:
        base[key] = default
    return base[key]


def _apply_changes(base_cfg: Dict, changes: Dict) -> Tuple[Dict, Dict]:
    # Apply nested changes into base_cfg in-place; return (updated_cfg, summary)
    applied = {}
    rejected = {}
    limits = dict(config.SAFE_LIMITS or {}) if bool(config.SAFETY_ENABLE) else {}

    def _within_limits(section: str, key: str, value) -> bool:
        if not limits:
            return True
        # Only numeric ranges are supported in safety limits
        try:
            rng = limits.get(key) or limits.get(f"{section}.{key}")
            if not rng or not isinstance(rng, (list, tuple)) or len(rng) != 2:
                return True
            lo, hi = rng
            if isinstance(value, (int, float)):
                return (lo is None or value >= lo) and (hi is None or value <= hi)
            return True
        except Exception:
            return True

    for section, section_changes in (changes or {}).items():
        sect = _ensure(base_cfg, section, {})
        for key, spec in (section_changes or {}).items():
            old = sect.get(key)
            new = _apply_leaf(old, spec)
            if new != old:
                if _within_limits(section, key, new):
                    sect[key] = new
                    applied.setdefault(section, {})[key] = {"from": old, "to": new, "op": spec.get("op")}
                else:
                    rejected.setdefault(section, {})[key] = {"from": old, "to": new, "op": spec.get("op"), "reason": "safety_limit"}
    summary = {"applied": applied}
    if rejected:
        summary["rejected"] = rejected
    return base_cfg, summary


def apply_proposal(proposal_file: Path | str | Dict) -> Path:
    # Load proposal
    if isinstance(proposal_file, (str, Path)):
        with Path(proposal_file).open("r", encoding="utf-8") as f:
            proposal = yaml.safe_load(f) or {}
    else:
        proposal = proposal_file

    changes = (proposal or {}).get("proposal", {}).get("changes", {})
    rationale = (proposal or {}).get("proposal", {}).get("rationale")
    cfg_path = config.CONFIG_YAML
    base = config._load_yaml(cfg_path) if cfg_path.exists() else {}
    updated, summary = _apply_changes(base, changes)

    # Persist updated config
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(updated, f, sort_keys=False)

    # Archive applied summary
    applied_dir = Path(config.APPLIED_DIR)
    applied_dir.mkdir(parents=True, exist_ok=True)
    out = applied_dir / f"applied_{config.RUN_ID}_{_timestamp()}.yaml"
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump({**summary, "source_proposal": proposal, "rationale": rationale}, f, sort_keys=False)
    n_applied = sum(len(v) for v in summary.get("applied", {}).values()) if summary.get("applied") else 0
    n_rej = sum(len(v) for v in summary.get("rejected", {}).values()) if summary.get("rejected") else 0
    logger.info(f"Applied {n_applied} changes, rejected {n_rej} -> {out}")
    return out
