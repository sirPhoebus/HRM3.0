from __future__ import annotations
import json
from pathlib import Path
from typing import Dict
import torch
import torch.nn as nn
import torch.optim as optim
from .. import config
from ..model import HierarchicalTransformer
from ..utils.logger import logger
from ..data.arc import build_arc_batch
from ..eval.arc_eval import evaluate_arc
from ..eval.arc_submit import generate_arc_submission


def _device() -> torch.device:
    if config.DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config.DEVICE)


def synthetic_training_step(model: HierarchicalTransformer) -> Dict:
    device = _device()
    B = int(config.TRAIN_BATCH_SIZE)
    T = int(config.TRAIN_SEQ_LEN)
    V = int(config.VOCAB_SIZE)

    # Random tokens, ensure PAD_ID appears sparsely (use configurable minimum token id)
    low = int(config.SYNTH_TOKEN_MIN)
    if low >= V:
        low = 1
    tokens = torch.randint(low=low, high=V, size=(B, T), device=device)
    inputs = tokens[:, :-1].contiguous()
    targets = tokens[:, 1:].contiguous()

    logits = model(inputs)
    # Align target length to logits
    L = logits.size(1)
    targets = targets[:, :L]

    loss_fn = nn.CrossEntropyLoss(ignore_index=int(config.PAD_ID))
    loss = loss_fn(logits.reshape(-1, V), targets.reshape(-1))
    return {"loss": loss, "seq_len_model": int(L)}


def training_step(model: HierarchicalTransformer) -> Dict:
    """
    One training step using ARC-AGI data when enabled and available, else synthetic tokens.
    Uses only global config.
    """
    device = _device()
    V = int(config.VOCAB_SIZE)
    pad_id = int(config.PAD_ID)
    batch = build_arc_batch()
    if batch is not None:
        inputs = batch["inputs"].to(device)
        targets = batch["targets"].to(device)
        logits = model(inputs)
        L = logits.size(1)
        targets = targets[:, :L]
        loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
        loss = loss_fn(logits.reshape(-1, V), targets.reshape(-1))
        return {"loss": loss, "seq_len_model": int(L)}
    # fallback
    return synthetic_training_step(model)


def train_minimal() -> Dict:
    device = _device()
    model = HierarchicalTransformer().to(device)
    model.train()

    opt = optim.AdamW(model.parameters(), lr=float(config.TRAIN_LR))

    metrics: Dict = {"steps": []}
    max_steps = int(config.TRAIN_MAX_STEPS)
    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        out = training_step(model)
        out["loss"].backward()
        opt.step()
        loss_float = float(out["loss"].detach().item())
        logger.info(f"Train step {step+1}/{max_steps}: loss={loss_float:.4f}, model_seq_len={out['seq_len_model']}")
        metrics["steps"].append({"loss": loss_float, "seq_len_model": out["seq_len_model"]})

    # Optional ARC evaluation
    if bool(config.ARC_ENABLE) and bool(config.ARC_EVAL_AFTER_TRAIN):
        try:
            eval_summary = evaluate_arc(model)
            metrics["arc_eval"] = eval_summary
        except Exception as e:
            logger.warning(f"ARC evaluation failed: {e}")

    # Optional ARC submission
    if bool(config.ARC_ENABLE) and bool(config.ARC_SUBMIT_AFTER_TRAIN):
        try:
            submit_info = generate_arc_submission(model)
            metrics["arc_submission"] = submit_info
        except Exception as e:
            logger.warning(f"ARC submission generation failed: {e}")

    # Save metrics
    out_dir = Path(getattr(config, "CURRENT_ITER_DIR", config.RUN_DIR) or config.RUN_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / config.TRAIN_METRICS_FILE).open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics

__all__ = ["train_minimal", "training_step", "synthetic_training_step"]
