from __future__ import annotations
import time
from typing import Dict
import torch
import torch.optim as optim
from .. import config
from ..model import HierarchicalTransformer
from ..utils.logger import logger
from .train import _device, training_step
from ..eval.arc_eval import evaluate_arc
from ..eval.arc_submit import generate_arc_submission


def train_with_agent() -> Dict:
    """
    Trainer agent with early stopping and walltime budget.
    - Uses global config only: EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA, TRAIN_MAX_WALLTIME_SEC,
      TRAIN_MAX_STEPS, TRAIN_LR, VAL_EVERY_N, etc.
    - Uses synthetic_training_step() for a minimal supervised signal.
    Returns metrics dict with steps and early stopping summary.
    """
    device = _device()
    model = HierarchicalTransformer().to(device)
    model.train()

    opt = optim.AdamW(model.parameters(), lr=float(config.TRAIN_LR))

    patience = int(config.EARLY_STOP_PATIENCE)
    min_delta = float(config.EARLY_STOP_MIN_DELTA)
    max_steps = int(config.TRAIN_MAX_STEPS)
    wall = int(config.TRAIN_MAX_WALLTIME_SEC)

    metrics: Dict = {"steps": [], "early_stopped": False, "stop_reason": "", "best": {}}
    best_loss = float("inf")
    best_step = -1
    start_ts = time.time()
    no_improve = 0

    for step in range(max_steps):
        if wall > 0 and (time.time() - start_ts) >= wall:
            metrics["early_stopped"] = True
            metrics["stop_reason"] = "walltime"
            break

        opt.zero_grad(set_to_none=True)
        out = training_step(model)
        out["loss"].backward()
        opt.step()

        loss_float = float(out["loss"].detach().item())
        seqL = int(out["seq_len_model"])
        metrics["steps"].append({"loss": loss_float, "seq_len_model": seqL, "time": float(time.time() - start_ts)})

        logger.info(
            f"Agent step {step+1}/{max_steps}: loss={loss_float:.4f}, model_seq_len={seqL}"
        )

        # Early stopping on training loss (proxy). Later, integrate proper val.
        if best_loss - loss_float >= min_delta:
            best_loss = loss_float
            best_step = step
            no_improve = 0
            metrics["best"] = {"step": best_step, "loss": best_loss}
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                metrics["early_stopped"] = True
                metrics["stop_reason"] = "patience"
                break

    if not metrics["early_stopped"] and not metrics.get("stop_reason"):
        metrics["stop_reason"] = "max_steps"

    return metrics

__all__ = ["train_with_agent"]
