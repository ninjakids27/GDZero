"""Policy/value network.

The level is seen as a *set* of nearby objects (type, position, size, rotation), not as
pixels. A transformer lets every object attend to every other one and to the player, so
the network can learn general rules ("a spike 3 blocks ahead while on the ground means
jump soon") that transfer to levels it has never seen, which is what sightreading needs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import protocol as P


_BF16: bool | None = None


def fast_bf16() -> bool:
    """bf16 autocast only where the GPU does bf16 matrix math natively. RDNA2 (the laptop's
    RX 6700S, gfx10xx) emulates it: transformer training ran 1.9 steps/s in bf16 vs 6.0 in fp32
    (Dec 12), so it trains in fp32 there."""
    global _BF16
    if _BF16 is None:
        _BF16 = torch.cuda.is_available()
        if _BF16 and torch.version.hip:
            arch = torch.cuda.get_device_properties(0).gcnArchName
            _BF16 = not arch.startswith(("gfx10", "gfx9"))  # gfx11+ (RDNA3) and gfx94x+ have it
    return _BF16


def amp_dtype() -> torch.dtype:
    """Mixed-precision type for training on this GPU: bf16 where it is native, else fp16 (needs a
    GradScaler). On the RX 6700S the transformer's step is memory-bound; fp16 halves the traffic."""
    return torch.bfloat16 if fast_bf16() else torch.float16


def build_model(config: dict) -> nn.Module:
    """Creates the network a checkpoint's config describes (old checkpoints: transformer).
    config["history"] = decision offsets: the player input gets HIST_FEATS of those past frames
    (history_features); the network itself just sees a wider player vector."""
    config = dict(config)
    arch = config.pop("arch", "transformer")
    history = list(config.pop("history", []) or [])
    base_dim = config.get("player_dim", P.PLAYER_FEATURES)
    if history:
        config["player_dim"] = base_dim + len(HIST_FEATS) * len(history)
    if arch == "mlp":
        model = GDPolicyMLP(**config)
    elif arch == "raster":
        model = GDRasterNet(**config)
    else:
        model = GDPolicy(**config)
    if history:
        model.config["player_dim"] = base_dim
        model.config["history"] = history
    return model


# Frame history (theory section: GD needs velocity/landing context, but past *actions* invite the
# copycat shortcut, so only past player states): y relative to now, y velocity, on ground, orb,
# upside-down, for each offset (in decisions; clamped to the level start).
HIST_FEATS = [0, 1, 14, 16, 10]


def history_features(seq: torch.Tensor, j: torch.Tensor, offsets: list[int]) -> torch.Tensor:
    """seq: [T, F] player rows of one run; j: [B] decision indices -> [B, F + 5 * len(offsets)]."""
    base = seq[j]
    parts = [base]
    for o in offsets:
        q = seq[(j - o).clamp(min=0)][:, HIST_FEATS].clone()
        q[:, 0] = q[:, 0] - base[:, 0]
        parts.append(q)
    return torch.cat(parts, 1)


# ---- GD-specific input encodings (docs/architecture.tex, "A theory of the GD problem") ----
# Object rows as sent by the mod (Observation.cpp): dx/720, dy/360, w/120, h/120, sin, cos,
# seconds-to-reach, param, then a one-hot category. Window: 90 units behind, 720 ahead, +-360.
X_SCALE, Y_SCALE, S_SCALE = 720.0, 360.0, 120.0
MODE_SLICE = slice(2, 13)  # player[2:13]: cube..swing, upside-down, mini, speed


def hitbox_edges(objects: torch.Tensor) -> torch.Tensor:
    """[..., F] -> [..., 4]: left, right, bottom, top edge of each hitbox relative to the
    player, in blocks of 30 units. Collisions are decided by edges, not centres."""
    dx, dy = objects[..., 0] * X_SCALE, objects[..., 1] * Y_SCALE
    hw, hh = objects[..., 2] * S_SCALE / 2, objects[..., 3] * S_SCALE / 2
    return torch.stack([dx - hw, dx + hw, dy - hh, dy + hh], -1) / 30.0


class FourierEdges(nn.Module):
    """Multi-scale sin/cos of the hitbox edges and the time-to-reach (Tancik et al. 2020;
    positional encoding as in NeRF, Mildenhall et al. 2020): a network fed raw coordinates
    learns smooth functions first (spectral bias, Rahaman et al. 2019), but "jump when the
    spike's left edge is 2.3 blocks away" is a sharp threshold."""

    def __init__(self, bands: int = 6):
        super().__init__()
        # Wavelengths from ~0.4 to ~13 blocks (edges) / 0.03 to 1 s (time).
        self.register_buffer("freq", (2.0 ** torch.arange(bands)) * torch.pi / 13.0)
        self.out_dim = 5 * 2 * bands

    def forward(self, objects: torch.Tensor) -> torch.Tensor:
        v = torch.cat([hitbox_edges(objects), objects[..., 6:7] * 13.0], -1)  # time in ~13 s units
        a = v[..., None] * self.freq
        return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def encoder_layer(layer: nn.TransformerEncoderLayer, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    """nn.TransformerEncoderLayer's forward (norm_first, GELU, no dropout) written out, same weights.
    On the RX 6700S (ROCm, gfx1030 kernels) PyTorch's attention path ran 2.6x slower than this plain
    softmax(QK^T)V: a whole training step 385 -> see the research log. pad [B,N] True = ignore."""
    B, N, D = x.shape
    att_mod = layer.self_attn
    H = att_mod.num_heads
    h = layer.norm1(x)
    q, k, v = F.linear(h, att_mod.in_proj_weight, att_mod.in_proj_bias).view(B, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
    att = (q @ k.transpose(-1, -2)) * (D // H) ** -0.5
    att = att.masked_fill(pad[:, None, None, :], float("-inf")).softmax(-1)
    x = x + att_mod.out_proj((att @ v).transpose(1, 2).reshape(B, N, D))
    return x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))


class GDPolicy(nn.Module):
    def __init__(self, d_model: int = 128, layers: int = 3, heads: int = 4, hidden: int = 256,
                 player_dim: int = P.PLAYER_FEATURES, fourier: int = 0, film: bool = False):
        super().__init__()
        self.config = dict(d_model=d_model, layers=layers, heads=heads, hidden=hidden, player_dim=player_dim)
        if fourier:  # only stored when used, so old checkpoints' configs still match
            self.config["fourier"] = fourier
        if film:
            self.config["film"] = True
        self.fourier = FourierEdges(fourier) if fourier else None
        n_obj = P.OBJ_FEATURES + 4 + (self.fourier.out_dim if fourier else 0) if fourier else P.OBJ_FEATURES
        self.obj_in = nn.Sequential(
            nn.Linear(n_obj, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # FiLM (Perez et al. 2018): the game mode rescales every object token, since the same
        # spike asks for a different answer from a cube, a ship or a wave.
        self.film = nn.Linear(MODE_SLICE.stop - MODE_SLICE.start, 2 * d_model) if film else None
        if film:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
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
        if self.fourier is not None:
            objects = torch.cat([objects, hitbox_edges(objects), self.fourier(objects)], -1)
        obj = self.obj_in(objects)
        if self.film is not None:
            g, b = self.film(player[:, MODE_SLICE]).chunk(2, -1)
            obj = obj * (1 + g[:, None]) + b[:, None]
        tokens = torch.cat([self.player_in(player)[:, None], obj], 1)
        h = tokens
        for layer in self.encoder.layers:
            h = encoder_layer(layer, h, mask)
        h = self.norm(h)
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


# Category groups for the raster (protocol.Category order, see src/Protocol.hpp).
RASTER_GROUPS = [
    [0, 2, 3],            # solid, slope, breakable: things to stand on or hit
    [1],                  # hazards
    [4, 5, 6, 7, 8],      # pads
    list(range(9, 20)),   # orbs
    [20, 21, 22],         # gravity portals
    list(range(23, 31)),  # mode portals
    [31, 32, 33, 34, 35, 36, 37],  # size, dual, solo, teleport, speed, other
]


class GDRasterNet(nn.Module):
    """Egocentric hitbox raster + CNN: the objects are drawn into a grid around the player
    (one channel per kind of object, soft edges so positions keep sub-cell precision) and a
    small CNN reads it, as Atari agents read pixels (Mnih et al. 2015) but without
    decoration. Convolutions share weights across positions: a gap or a spike pattern is
    recognised wherever it is, and free space between objects is visible directly, which a
    set of object tokens has to work out pair by pair."""

    def __init__(self, cell: float = 15.0, channels: int = 32, hidden: int = 256,
                 player_dim: int = P.PLAYER_FEATURES, d_model: int = 0, layers: int = 0, heads: int = 0):
        super().__init__()
        self.config = dict(arch="raster", cell=cell, channels=channels, hidden=hidden, player_dim=player_dim)
        self.cell = cell
        x0, x1, y = -90.0, 720.0, 360.0
        self.register_buffer("xs", torch.arange(x0, x1, cell))      # cell left edges
        self.register_buffer("ys", torch.arange(-y, y, cell))
        groups = torch.zeros(P.NUM_CATEGORIES, len(RASTER_GROUPS))
        for gi, cats in enumerate(RASTER_GROUPS):
            groups[cats, gi] = 1.0
        self.register_buffer("groups", groups)
        c = channels
        self.cnn = nn.Sequential(
            nn.Conv2d(len(RASTER_GROUPS), c, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), nn.GELU())
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, len(RASTER_GROUPS), len(self.ys), len(self.xs))).numel()
        self.player_in = nn.Sequential(nn.Linear(player_dim, hidden), nn.GELU())
        self.trunk = nn.Sequential(nn.Linear(n_flat + hidden, hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden), nn.GELU())
        self.pi = nn.Linear(hidden, 2)
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def raster(self, objects: torch.Tensor, num_objects: torch.Tensor) -> torch.Tensor:
        """[B,K,F] -> [B, groups, Gy, Gx], each cell = fraction covered by that kind of object."""
        B, K, _ = objects.shape
        e = hitbox_edges(objects) * 30.0  # back to game units
        valid = (torch.arange(K, device=objects.device)[None] < num_objects[:, None]).to(objects.dtype)
        ox = ((torch.minimum(e[..., 1:2], self.xs + self.cell) - torch.maximum(e[..., 0:1], self.xs))
              .clamp(min=0) / self.cell)                                     # [B,K,Gx]
        oy = ((torch.minimum(e[..., 3:4], self.ys + self.cell) - torch.maximum(e[..., 2:3], self.ys))
              .clamp(min=0) / self.cell)                                     # [B,K,Gy]
        g = (objects[..., P.OBJ_BASE_FEATURES:] @ self.groups) * valid[..., None]  # [B,K,C]
        gy = (g[..., :, None] * oy[..., None, :]).flatten(2)                 # [B,K,C*Gy]
        img = torch.bmm(gy.transpose(1, 2), ox)                              # [B,C*Gy,Gx]
        return img.view(B, len(RASTER_GROUPS), len(self.ys), len(self.xs)).clamp(max=1.0)

    def forward(self, player: torch.Tensor, objects: torch.Tensor, num_objects: torch.Tensor):
        img = self.raster(objects.float(), num_objects)
        x = torch.cat([self.cnn(img).flatten(1), self.player_in(player)], -1)
        x = self.trunk(x)
        return self.pi(x), self.v(x).squeeze(-1)
