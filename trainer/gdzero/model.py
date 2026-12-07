"""Policy/value network.

The level is seen as a *set* of nearby objects (type, position, size, rotation), not as
pixels. A transformer lets every object attend to every other one and to the player, so
the network can learn general rules ("a spike 3 blocks ahead while on the ground means
jump soon") that transfer to levels it has never seen, which is what sightreading needs.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import protocol as P


def build_model(config: dict) -> nn.Module:
    """Creates the network a checkpoint's config describes (old checkpoints: transformer)."""
    config = dict(config)
    arch = config.pop("arch", "transformer")
    if arch == "mlp":
        return GDPolicyMLP(**config)
    return GDPolicy(**config)


class GDPolicy(nn.Module):
    def __init__(self, d_model: int = 128, layers: int = 3, heads: int = 4, hidden: int = 256,
                 player_dim: int = P.PLAYER_FEATURES):
        super().__init__()
        self.config = dict(d_model=d_model, layers=layers, heads=heads, hidden=hidden, player_dim=player_dim)
        self.obj_in = nn.Sequential(
            nn.Linear(P.OBJ_FEATURES, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.player_in = nn.Sequential(
            nn.Linear(player_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=4 * d_model, dropout=0.0,
            batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.trunk = nn.Sequential(
            nn.Linear(2 * d_model, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.pi = nn.Linear(hidden, 2)   # logits for [release, hold]
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, player: torch.Tensor, objects: torch.Tensor, num_objects: torch.Tensor):
        """player [B,P], objects [B,K,F], num_objects [B] -> (logits [B,2], value [B])"""
        B, K, _ = objects.shape
        pad = torch.arange(K, device=objects.device)[None, :] >= num_objects[:, None]
        # The player token comes first so no row is ever fully masked.
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=objects.device), pad], 1)
        tokens = torch.cat([self.player_in(player)[:, None], self.obj_in(objects)], 1)
        h = self.norm(self.encoder(tokens, src_key_padding_mask=mask))
        pooled, _ = self.pool(h[:, :1], h, h, key_padding_mask=mask, need_weights=False)
        x = self.trunk(torch.cat([h[:, 0], pooled[:, 0]], -1))
        return self.pi(x), self.v(x).squeeze(-1)


class GDPolicyMLP(nn.Module):
    """Experiment: a plain MLP over the nearest `slots` objects (as sent: nearest first).

    No attention, so it can't generalise across object order as well, but it is ~4x faster
    and memorises exact runs (what backplay needs) more easily.
    """

    def __init__(self, slots: int = 32, hidden: int = 512, d_model: int = 0, layers: int = 0,
                 heads: int = 0, player_dim: int = P.PLAYER_FEATURES):
        super().__init__()
        self.config = dict(arch="mlp", slots=slots, hidden=hidden, player_dim=player_dim)
        self.slots = slots
        n_in = player_dim + slots * P.OBJ_FEATURES
        self.body = nn.Sequential(
            nn.Linear(n_in, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.pi = nn.Linear(hidden, 2)
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, player: torch.Tensor, objects: torch.Tensor, num_objects: torch.Tensor):
        B, K, F = objects.shape
        k = min(self.slots, K)
        objs = objects[:, :k]
        valid = (torch.arange(k, device=objects.device)[None, :] < num_objects[:, None]).to(objs.dtype)
        objs = objs * valid[..., None]
        if k < self.slots:
            objs = torch.cat([objs, objs.new_zeros(B, self.slots - k, F)], 1)
        x = self.body(torch.cat([player, objs.reshape(B, -1)], -1))
        return self.pi(x), self.v(x).squeeze(-1)
