from __future__ import annotations
import torch
import torch.nn as nn
from typing import Optional, Tuple
from .. import config

class ACTBlock(nn.Module):
    """
    Adaptive Computation Time (ACT) wrapper for a per-position state sequence.
    Applies an inner transition module repeatedly until halting.

    Inputs: (B, T, D) state and optional mask (B, T) with 1 for valid.
    Returns: (B, T, D) halting-weighted output and the number of updates per position.
    """

    def __init__(self, transition: nn.Module):
        super().__init__()
        self.transition = transition
        self.halting = nn.Sequential(
            nn.LayerNorm(config.D_MODEL),
            nn.Linear(config.D_MODEL, 1),
        )
        self.sigmoid = nn.Sigmoid()
        self.max_steps = int(config.MAX_ACT_STEPS)
        self.threshold = float(config.HALTING_THRESHOLD)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        device = x.device
        halting_prob = torch.zeros(B, T, device=device)
        remainders = torch.zeros(B, T, device=device)
        n_updates = torch.zeros(B, T, device=device)
        weights = torch.zeros(B, T, device=device)
        y = torch.zeros_like(x)

        still_running = torch.ones(B, T, dtype=torch.bool, device=device)
        if mask is not None:
            still_running = still_running & mask.bool()

        for _ in range(self.max_steps):
            x = self.transition(x)
            p = self.sigmoid(self.halting(x)).squeeze(-1)
            p = torch.where(still_running, p, torch.zeros_like(p))

            new_halted = (halting_prob + p > self.threshold) & still_running
            still_running = still_running & ~new_halted

            # Determine halting probabilities for this step
            halting_this_step = torch.where(new_halted, self.threshold - halting_prob, p)
            halting_this_step = torch.clamp_min(halting_this_step, 0.0)

            halting_prob = halting_prob + halting_this_step
            n_updates = n_updates + (still_running | new_halted).float()
            weights = halting_this_step

            y = y + (x * weights.unsqueeze(-1))

            if not still_running.any():
                break

        # Add remainder where needed
        remainder = (self.threshold - halting_prob).clamp(min=0.0)
        if remainder.max() > 0:
            y = y + x * remainder.unsqueeze(-1)
            remainders = remainder
        return y, n_updates
