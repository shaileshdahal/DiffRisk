"""MNAR-aware encoder: extends SMART with a missingness context vector and per-variable gate."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.utils import length_to_mask
from models.smart import (
    MLPEmbedder, BasicBlock, PositionalEncoding
)


class MissEncoder(nn.Module):
    """
    Encodes per-variable observation rates into a missingness context vector.
    Input:  delta [B,N]  (fraction of observed timesteps per variable)
    Output: z_i [B,d_miss], delta_hat [B,N]
    """

    def __init__(self, n_vars: int, d_miss: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_vars, d_miss * 2),
            nn.GELU(),
            nn.Linear(d_miss * 2, d_miss),
        )
        # Self-supervised reconstruction head:
        # z_i → δ̂_i  for L_miss = MSE(δ̂, δ)
        self.recon = nn.Linear(d_miss, n_vars)

    def forward(self, delta: torch.Tensor):
        z_i = self.mlp(delta)
        delta_hat = torch.sigmoid(self.recon(z_i))  # keep in [0,1] range
        return z_i, delta_hat


class MNARGatedEncoder(nn.Module):
    """
    SMART encoder with MNAR gating.
    Input:  x [B,T,N], mask [B,T,N], lens [B]
    Output: h [B,N,T+1,d_model], z_i [B,d_miss]
    """

    def __init__(self, args):
        super().__init__()
        d = args.d_model
        N = args.input_dim

        self.embedder = MLPEmbedder(d)
        self.query    = nn.Parameter(torch.zeros(N, 1, d))
        self.query.data.normal_(mean=0.0, std=0.02)
        self.pos_enc  = PositionalEncoding(d, n_position=args.max_len + 1)
        self.blocks   = nn.ModuleList([
            BasicBlock(dim=d, num_heads=args.n_heads,
                       mlp_ratio=4., proj_drop=args.dropout)
            for _ in range(args.e_layers)
        ])

        self.d_miss   = d  # use same dim as d_model by default
        self.miss_enc = MissEncoder(n_vars=N, d_miss=d)
        # Per-variable scalar gate: z_i [B, d] → gate [B, N]
        self.gate_proj = nn.Linear(d, N)

    def forward(self, x, mask, lens, **kwargs):
        B, T, N = x.shape
        device  = x.device

        delta = mask.float().mean(dim=1)
        z_i, delta_hat = self.miss_enc(delta)
        self._delta_hat = delta_hat
        self._delta     = delta

        h = self.embedder(x, mask)
        h = torch.cat((self.query.repeat(B, 1, 1, 1), h), dim=2)
        h = self.pos_enc(h)

        gate = torch.sigmoid(self.gate_proj(z_i))
        h    = h * gate[:, :, None, None]

        lens_mask = length_to_mask(lens + 1, max_len=h.shape[2])
        mask_with_cls = torch.cat(
            (torch.ones(B, 1, N, device=device, dtype=mask.dtype), mask), dim=1
        ).transpose(1, 2).float()

        for block in self.blocks:
            h = block(h, mask_with_cls, lens, lens_mask)

        return h, z_i
