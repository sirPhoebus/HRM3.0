from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from . import config
from .utils.logger import setup_logger, logger
from .arxiv_miner import fetch_recent_papers
from .concept_extractor import mine_concepts
from .evolution import propose_updates, save_proposal, apply_proposal
from .training.train import train_minimal
from .training.agent import train_with_agent
from .memory import write_knowledge, get_last_run
from .gating import should_apply_proposal
from .objective import compute_objective
from .objective_controller import select_weights, update_state
from .memory import get_runs, get_controller_state, set_controller_state


def persist_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_cycle() -> int:
    # 1) Mine arXiv
    papers = fetch_recent_papers()
    out_dir = Path(getattr(config, "CURRENT_ITER_DIR", config.RUN_DIR) or config.RUN_DIR)
    persist_json(out_dir / config.ARXIV_PAPERS_FILE, papers)

    # 2) Extract concepts
    keywords, annotated = mine_concepts(papers)
    persist_json(out_dir / config.CONCEPTS_FILE, {"keywords": keywords, "papers": annotated})

    # 2b) Persist knowledge base (papers + derived design genes)
    try:
        run_info = {
            "run_id": getattr(config, "RUN_ID", "unknown"),
            "time": time.time(),
            "num_papers": len(papers),
            "num_keywords": len(keywords),
        }
        kb_path = write_knowledge(annotated, run_info)
        logger.info(f"Knowledge updated at {kb_path}")
    except Exception as e:
        logger.warning(f"Knowledge persistence skipped: {e}")

    # 3) Propose updates
    proposal, hits = propose_updates(keywords)
    prop_path = save_proposal(proposal)
    try:
        persist_json(out_dir / config.PROPOSAL_JSON_NAME, {"proposal": proposal, "hits": hits, "saved_file": str(prop_path)})
    except Exception:
        pass

    # 4) Apply updates (if gated/accepted)
    applied_path = None
    last_run = {}
    try:
        last_run = get_last_run()
    except Exception:
        last_run = {}
    # Gate using last run's objective J when improvement is required
    gate_ok = should_apply_proposal(
        hits,
        prev_objective=(last_run or {}).get("objective", {}).get("J"),
        last_run=last_run,
    )
    if gate_ok and hits:
        applied_path = apply_proposal(prop_path)
        logger.info(f"Applied proposal -> {applied_path}")
    else:
        logger.info("No proposal applied this cycle (gating/acceptance conditions not met)")

    # 5) Minimal training/forward check
    try:
        if bool(config.TRAIN_USE_AGENT):
            metrics = train_with_agent()
        else:
            metrics = train_minimal()
        persist_json(out_dir / config.TRAIN_SUMMARY_FILE, metrics)
        # Select dynamic weights (bandit/pareto/rl/fixed)
        try:
            history = get_runs()
        except Exception:
            history = []
        try:
            ctrl_state = get_controller_state()
        except Exception:
            ctrl_state = {}
        weights, ctrl_state2 = select_weights(ctrl_state, history)
        # Compute and persist multi-objective score with selected weights
        obj = compute_objective(metrics, weights=weights)
        persist_json(out_dir / config.OBJECTIVE_FILE, obj)
        # Update controller state with observed reward (J) and persist
        try:
            ctrl_state3 = update_state(ctrl_state2, weights, float(obj.get("J", 0.0)), obj)
            set_controller_state(ctrl_state3)
        except Exception as e_upd:
            logger.warning(f"Controller state update skipped: {e_upd}")
        try:
            run_info2 = {
                "run_id": getattr(config, "RUN_ID", "unknown"),
                "time": time.time(),
                "objective": obj,
                "weights_mode": str(getattr(config, "WEIGHTS_MODE", "fixed")),
                "objective_weights": weights,
                "metrics": metrics,
            }
            kb_path2 = write_knowledge([], run_info2)
            logger.info(f"Objective appended to knowledge at {kb_path2}")
        except Exception as e2:
            logger.warning(f"Objective persistence skipped: {e2}")
    except Exception as e:
        logger.exception(f"Training failed: {e}")

    logger.info("Evolution cycle complete; exiting to allow Docker restart")
    return 0


def main() -> int:
    setup_logger("self_evolver")
    iterations = int(getattr(config, "ITERATIONS", 1) or 1)
    for i in range(iterations):
        logger.info(f"Starting evolution cycle {i+1}/{iterations}")
        # Set per-iteration directory
        iter_dir = Path(config.RUN_DIR) / f"{config.ITER_DIR_PREFIX}{i+1:0{config.ITER_DIR_PAD}d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        try:
            # update runtime-global for other modules
            config.CURRENT_ITER_DIR = str(iter_dir)
        except Exception:
            pass
        rc = run_cycle()
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
