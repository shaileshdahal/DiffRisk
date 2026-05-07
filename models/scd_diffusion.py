"""SCD Diffusion: score network, DDPM loss, MNAR classifier."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def get_alpha_bar(diff_steps: int, device=None) -> torch.Tensor:
    t  = torch.arange(diff_steps + 1, dtype=torch.float32)
    f  = torch.cos((t / diff_steps + 0.008) / 1.008 * math.pi / 2) ** 2
    ab = (f / f[0]).clamp(min=1e-5)
    return ab.to(device) if device else ab


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half  = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    emb   = t[:, None].float() * freqs[None]
    return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


def compute_var_weights(train_dataset, n_vars: int,
                        device=None) -> torch.Tensor:
    """Returns inverse observation-rate weights [N]; rarely-observed vars get higher weight."""
    delta_sum = torch.zeros(n_vars)
    count     = 0
    for item in train_dataset:
        mask      = torch.tensor(item['mask']).float()
        delta_sum += mask.mean(dim=0)
        count     += 1
    obs_rate = delta_sum / max(count, 1)
    w = 1.0 / (obs_rate + 0.1)
    w = w / w.mean()
    return w.to(device) if device else w


class SCDScoreNetwork(nn.Module):
    """
    Score network for DDPM on per-variable CLS tokens.
    Input:  r_t [B,N,d], t [B], zc [B,N,d], z_i [B,d_miss]
    Output: ε_pred [B,N,d]
    """

    def __init__(self, N: int, d: int, d_miss: int,
                 d_hidden: int = 128, diff_steps: int = 100,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.N          = N
        self.diff_steps = diff_steps

        self.fc_in = spectral_norm(nn.Linear(d, d_hidden))
        self.t_proj = nn.Sequential(
            spectral_norm(nn.Linear(d_hidden, d_hidden)),
            nn.GELU(),
            spectral_norm(nn.Linear(d_hidden, d_hidden)),
        )
        self.film_proj = nn.Sequential(
            spectral_norm(nn.Linear(d_miss, d_hidden * 2)),
            nn.GELU(),
            spectral_norm(nn.Linear(d_hidden * 2, d_hidden * 2)),
        )
        self.cond_proj = spectral_norm(nn.Linear(d, d_hidden))
        self.cond_attn = nn.MultiheadAttention(
            d_hidden, n_heads, dropout=dropout, batch_first=True)
        self.norm_cond  = nn.LayerNorm(d_hidden)
        self.cross_attn = nn.MultiheadAttention(
            d_hidden, n_heads, dropout=dropout, batch_first=True)
        self.norm_attn  = nn.LayerNorm(d_hidden)
        self.norm_out = nn.LayerNorm(d_hidden)
        self.fc_out   = spectral_norm(nn.Linear(d_hidden, d))
        self.var_embed = nn.Embedding(N, d_hidden)

    def forward(self,
                r_t: torch.Tensor,   # [B, N, d]   noisy ZT at timestep t
                t:   torch.Tensor,   # [B]          diffusion timestep
                zc:  torch.Tensor,   # [B, N, d]   conditioning CLS (C cells)
                z_i: torch.Tensor,   # [B, d_miss]  global MNAR scalar
                ) -> torch.Tensor:
        B, N, _ = r_t.shape
        device  = r_t.device

        v_emb = self.var_embed(torch.arange(N, device=device))
        h = self.fc_in(r_t) + v_emb[None]

        t_emb = self.t_proj(timestep_embedding(t, self.fc_in.out_features))
        h = h + t_emb[:, None, :]

        film = self.film_proj(z_i)
        gamma, beta = film.chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, None, :]) + beta[:, None, :]

        zc_proj   = F.gelu(self.cond_proj(zc))
        h_cond, _ = self.cond_attn(h, zc_proj, zc_proj)
        h         = self.norm_cond(h + h_cond)
        h = F.gelu(h)

        h_attn, _ = self.cross_attn(h, h, h)
        h         = self.norm_attn(h + h_attn)

        return self.fc_out(self.norm_out(h))


def compute_scd_diffusion_loss(
    r_0:         torch.Tensor,   # [B, N, d]   clean target CLS
    zc:          torch.Tensor,   # [B, N, d]   conditioning CLS
    z_i:         torch.Tensor,   # [B, d_miss] MNAR scalar
    score_net:   SCDScoreNetwork,
    alpha_bar:   torch.Tensor,   # [diff_steps+1]
    var_weights: torch.Tensor,   # [N]
) -> torch.Tensor:
    """DDPM ε-prediction loss weighted by per-variable observation rate. Returns scalar."""
    B, N, d = r_0.shape
    T       = score_net.diff_steps

    t    = torch.randint(1, T + 1, (B,), device=r_0.device)
    ab_t = alpha_bar[t].view(B, 1, 1)
    eps  = torch.randn_like(r_0)
    r_t  = ab_t.sqrt() * r_0 + (1.0 - ab_t).sqrt() * eps

    eps_pred = score_net(r_t, t, zc, z_i)
    w    = var_weights.to(r_0.device).view(1, N, 1)
    return ((eps_pred - eps) ** 2 * w).mean()


class MNARClassifier(nn.Module):
    """
    Classifier on per-variable CLS tokens + MNAR context.
    Input:  h [B,N,T+1,d], z_i [B,d_miss]
    Output: logits [B, num_class]
    """
    def __init__(self, args, d_miss: int):
        super().__init__()
        d = args.d_model
        N = args.input_dim
        self.z_proj = nn.Linear(d_miss, d)
        self.norm   = nn.LayerNorm(d)
        self.out    = nn.Linear(N * d, args.num_class)
        self.drop   = nn.Dropout(args.dropout)

    def forward(self, h: torch.Tensor, z_i: torch.Tensor, **kwargs):
        B, N, T1, d = h.shape
        cls = h[:, :, 0, :]                        # [B, N, d]  Zc CLS tokens
        cls = cls + self.z_proj(z_i)[:, None, :]   # add MNAR context broadcast
        cls = self.norm(cls)
        return self.out(self.drop(cls.reshape(B, -1)))
