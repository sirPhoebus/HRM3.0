from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List
import torch
from .. import config
from ..utils.logger import logger
from .arc_eval import _load_consolidated, _eval_single


def generate_arc_submission(model) -> Dict[str, Any]:
    """
    Generate predictions for arc-agi_test-challenges.json (or configured test file).
    Writes JSON to RUN_DIR/ARC_SUBMISSION_OUT. Returns summary info.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model.to(device)

    challenges_file = str(config.ARC_TEST_FILE)
    challenges = _load_consolidated(challenges_file)
    ids = list(challenges.keys())[: int(config.ARC_MAX_TASKS)]

    submission: Dict[str, Any] = {}
    for tid in ids:
        task = challenges.get(tid, {})
        train_pairs = task.get("train", []) or []
        test_list = task.get("test", []) or []
        preds: List[List[List[int]]] = []
        for item in test_list:
            inp = item.get("input") if isinstance(item, dict) else item
            out = _eval_single(model, train_pairs, inp, None, device)
            preds.append(out["pred"])  # best-of-two
        submission[tid] = preds if len(preds) > 1 else preds[0]

    run_dir = Path(config.RUN_DIR)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / str(config.ARC_SUBMISSION_OUT)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(submission, f)
    logger.info(f"ARC submission written: {out_path}")
    return {"path": str(out_path), "tasks": len(submission)}


__all__ = ["generate_arc_submission"]
