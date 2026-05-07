"""Intent-Driven Masking: biases pretraining mask toward MNAR-informative positions."""

import torch
import torch.nn.functional as F


class IntentMasker:
    """
    Computes class-conditional prototype masks and applies intent-biased masking.
    Input:  delta_proto [C,N] per-class observation rates, intent_weight in [0,1]
    """

    def __init__(self, delta_proto: torch.Tensor, intent_weight: float = 0.5):
        self.register_proto(delta_proto)
        self.intent_weight = intent_weight

    def register_proto(self, delta_proto: torch.Tensor):
        self.delta_proto = delta_proto   # [C, N]  CPU tensor

    @classmethod
    def from_dataset(cls, dataset, num_classes: int = 2,
                     intent_weight: float = 0.5):
        """One-time pre-pass over train data; returns IntentMasker with fitted prototypes."""
        all_delta  = []
        all_labels = []

        for item in dataset:
            mask   = torch.tensor(item['mask']).float()  # [T, N]
            labels = item['labels']

            # per-variable observation rate for this patient
            delta  = mask.mean(dim=0)                     # [N]
            all_delta.append(delta)

            # For binary: label is a scalar integer
            # For multi-label: label is a list — use first positive class or 0
            if isinstance(labels, (list, tuple)):
                lbl = int(max(labels)) if any(l > 0 for l in labels) else 0
            else:
                lbl = int(labels)
            all_labels.append(lbl)

        all_delta  = torch.stack(all_delta)    # [M, N]
        all_labels = torch.tensor(all_labels)  # [M]

        delta_proto = torch.zeros(num_classes, all_delta.shape[1])
        for c in range(num_classes):
            mask_c = (all_labels == c)
            if mask_c.sum() > 0:
                delta_proto[c] = all_delta[mask_c].mean(dim=0)
            else:
                delta_proto[c] = all_delta.mean(dim=0)

        return cls(delta_proto, intent_weight=intent_weight)

    @torch.no_grad()
    def mask(self, x: torch.Tensor, mask: torch.Tensor,
             labels: torch.Tensor,
             min_mask_ratio: float, max_mask_ratio: float):
        """
        Intent-biased top-k masking of observed cells.
        Input:  x [B,T,N], mask [B,T,N], labels [B]
        Output: (x_masked, mask_masked, pretrain_mask) each [B,T,N]
        """
        B, T, N = x.shape
        device  = x.device

        delta_proto = self.delta_proto.to(device)
        delta_i   = mask.float().mean(dim=1)
        proto_idx = labels.long().clamp(0, delta_proto.shape[0] - 1)
        delta_p   = delta_proto[proto_idx]

        intent_diff = (delta_i - delta_p).abs()
        intent_norm = intent_diff / (intent_diff.max(dim=1, keepdim=True).values + 1e-6)
        intent_cell = intent_norm.unsqueeze(1).expand(B, T, N)

        scores = (torch.rand(B, T, N, device=device) + self.intent_weight * intent_cell)
        scores = scores * mask.float()

        aug_mask = torch.zeros(B, T, N, dtype=torch.bool, device=device)
        for b in range(B):
            n_obs = int(mask[b].sum().item())
            if n_obs == 0:
                continue
            k_lo = max(1, int(min_mask_ratio * n_obs))
            k_hi = max(1, int(max_mask_ratio * n_obs))
            k    = torch.randint(k_lo, k_hi + 1, (1,)).item()
            flat_scores       = scores[b].reshape(-1)
            _, top_idx        = flat_scores.topk(k)
            flat_aug          = torch.zeros(T * N, dtype=torch.bool, device=device)
            flat_aug[top_idx] = True
            aug_mask[b]       = flat_aug.reshape(T, N)

        x_masked      = x    * (~aug_mask)
        mask_masked   = mask * (~aug_mask).float()
        pretrain_mask = mask * aug_mask.float()

        return x_masked, mask_masked, pretrain_mask
