from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
from .. import config
from .act import ACTBlock


def _device() -> torch.device:
    if config.DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config.DEVICE)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = None):
        super().__init__()
        max_len = int(max_len or config.POSENC_MAX_LEN)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(float(config.POSENC_BASE)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TokenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(config.VOCAB_SIZE, config.D_MODEL, padding_idx=config.PAD_ID)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.D_MODEL,
            nhead=config.N_HEADS,
            dim_feedforward=config.D_MODEL * int(config.FF_MULTIPLIER),
            dropout=config.DROPOUT,
            batch_first=True,
            activation=str(config.ACTIVATION),
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=config.N_LAYERS_TOKEN)
        self.pos = PositionalEncoding(config.D_MODEL, max_len=int(config.POSENC_MAX_LEN))

    def forward(self, tokens: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.emb(tokens)
        x = self.pos(x)
        x = self.enc(x, src_key_padding_mask=src_key_padding_mask)
        return x


class SegmentEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.D_MODEL,
            nhead=config.N_HEADS,
            dim_feedforward=config.D_MODEL * int(config.FF_MULTIPLIER),
            dropout=config.DROPOUT,
            batch_first=True,
            activation=str(config.ACTIVATION),
        )
        self.layer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.act = ACTBlock(self.layer)

    def forward(self, segs: torch.Tensor, seg_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Apply ACT over segment sequence
        y, _ = self.act(segs, mask=seg_mask)
        return y


class HierarchicalTransformer(nn.Module):
    """
    Two-level encoder with ACT at the segment level.
    - TokenEncoder encodes tokens.
    - Token states are mean-pooled per segment of length SEGMENT_LENGTH.
    - SegmentEncoder with ACT updates segment states.
    - Segment states are broadcast back to tokens.
    - Final LM head over tokens.
    """

    def __init__(self):
        super().__init__()
        self.token_enc = TokenEncoder()
        self.segment_enc = SegmentEncoder()
        self.token_fuser = nn.Linear(config.D_MODEL * 2, config.D_MODEL)
        self.head = nn.Linear(config.D_MODEL, config.VOCAB_SIZE)

    def _seg_partition(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        L = int(config.SEGMENT_LENGTH)
        S = (T + L - 1) // L
        pad_T = S * L
        if pad_T != T:
            pad = torch.zeros(B, pad_T - T, D, device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)
            if mask is not None:
                padm = torch.zeros(B, pad_T - T, device=mask.device, dtype=mask.dtype)
                mask = torch.cat([mask, padm], dim=1)
        x = x.view(B, S, L, D)
        if mask is None:
            seg_mask = torch.ones(B, S, device=x.device, dtype=torch.bool)
            tok_mask = torch.ones(B, S, L, device=x.device, dtype=torch.bool)
        else:
            tok_mask = mask.view(B, S, L).bool()
            seg_mask = tok_mask.any(dim=2)
        # mean pool over valid tokens in each segment
        denom = tok_mask.float().sum(dim=2).clamp(min=1.0).unsqueeze(-1)
        segs = (x * tok_mask.unsqueeze(-1).float()).sum(dim=2) / denom
        return segs, seg_mask, tok_mask

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        device = _device()
        tokens = tokens.to(device)
        pad_mask = tokens.eq(config.PAD_ID)
        tok_states = self.token_enc(tokens, src_key_padding_mask=pad_mask)
        segs, seg_mask, tok_mask = self._seg_partition(tok_states, ~pad_mask)
        seg_states = self.segment_enc(segs, seg_mask)
        # Broadcast segment states back to tokens
        B = tok_states.size(0)
        D = tok_states.size(-1)
        S = (tok_states.size(1) + int(config.SEGMENT_LENGTH) - 1) // int(config.SEGMENT_LENGTH)
        L = int(config.SEGMENT_LENGTH)
        seg_states_rep = seg_states.unsqueeze(2).expand(B, S, L, D).contiguous().view(B, S * L, D)
        T = tok_states.size(1)
        limit = min(T, seg_states_rep.size(1))
        tok_states = tok_states[:, :limit, :]
        seg_states_rep = seg_states_rep[:, :limit, :]
        fused = torch.cat([tok_states, seg_states_rep], dim=-1)
        fused = self.token_fuser(fused)
        logits = self.head(fused)
        return logits
