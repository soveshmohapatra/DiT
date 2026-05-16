"""
Diffusion Transformer (DiT) — From Scratch in Pure PyTorch
============================================================
Peebles & Xie, 2023. The architecture that replaced the U-Net in DDPM
and powers SD3, Sora, and most modern image/video diffusion models.

Structure:
    image x_t  ─►  PatchEmbed (split into patches, linearly embed)
                                                       │
                                                       ▼
    time t  ─►  sinusoidal embed ─►  MLP  ─►  c    ─► (gamma, beta, alpha) for each block
    class y ─►  embedding table  ─►  + c                via adaLN-Zero MLP
                                                       │
                                                       ▼
    tokens + position embed  ─►  [ DiT Block ] × N  ─►  Linear  ─►  ε_pred (patches)
                                                       │
                                                       ▼
                                                un-patchify

Each DiT block is:
    h = LayerNorm(x) * (1 + gamma_a) + beta_a    # adaLN modulation
    x = x + alpha_a * SelfAttention(h)
    h = LayerNorm(x) * (1 + gamma_m) + beta_m
    x = x + alpha_m * MLP(h)

The (gamma, beta, alpha) parameters are produced by a small MLP from the
combined (time + class) conditioning vector. Initialising the alpha MLP
to zero ("adaLN-Zero") means every block starts as the identity, which
empirically gives much faster training than naive conditioning.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion import timestep_embedding


# ---------------------------------------------------------------------------
class PatchEmbed(nn.Module):
    """Conv-based patch embedding: (B, C, H, W) -> (B, N_patches, hidden)."""

    def __init__(self, img_size: int, patch_size: int, in_channels: int, hidden: int):
        super().__init__()
        assert img_size % patch_size == 0
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, hidden, kernel_size=patch_size,
                              stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                       # (B, hidden, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)       # (B, N, hidden)
        return x


# ---------------------------------------------------------------------------
class Attention(nn.Module):
    """Standard multi-head self-attention (no causal mask -- it's an image)."""

    def __init__(self, hidden, n_heads):
        super().__init__()
        assert hidden % n_heads == 0
        self.n_heads = n_heads
        self.d_head = hidden // n_heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.reshape(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.reshape(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.reshape(B, N, self.n_heads, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().reshape(B, N, C)
        return self.proj(y)


# ---------------------------------------------------------------------------
class DiTBlock(nn.Module):
    """A single DiT block with adaLN-Zero conditioning."""

    def __init__(self, hidden, n_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.attn = Attention(hidden, n_heads)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False)
        h = int(hidden * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, h),
            nn.GELU(),
            nn.Linear(h, hidden),
        )
        # Six modulation parameters per block, all linear in the conditioning vector
        self.adaLN_modulation = nn.Linear(hidden, 6 * hidden)
        # adaLN-Zero: zero this so the block initially behaves as identity
        nn.init.zeros_(self.adaLN_modulation.weight)
        nn.init.zeros_(self.adaLN_modulation.bias)

    def forward(self, x, c):
        params = self.adaLN_modulation(c).unsqueeze(1)        # (B, 1, 6H)
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = params.chunk(6, dim=-1)
        x = x + alpha1 * self.attn(self.norm1(x) * (1 + gamma1) + beta1)
        x = x + alpha2 * self.mlp(self.norm2(x) * (1 + gamma2) + beta2)
        return x


# ---------------------------------------------------------------------------
class DiT(nn.Module):
    """
    The full Diffusion Transformer.
    Conditions on a timestep t and (optionally) a class label y.
    """

    def __init__(self, img_size=16, patch_size=4, in_channels=3,
                 hidden=64, n_layers=4, n_heads=4, num_classes=16,
                 use_class_cond=True):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.hidden = hidden
        self.use_class_cond = use_class_cond

        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, hidden)
        n_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, hidden))
        nn.init.normal_(self.pos_embed, std=0.02)

        # Time embedding pipeline: sinusoidal -> MLP
        self.t_embed = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # Class embedding (small table) — no CFG drop in this implementation
        if use_class_cond:
            self.y_embed = nn.Embedding(num_classes, hidden)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden, n_heads) for _ in range(n_layers)
        ])

        # Final layer: LayerNorm with conditioning -> linear -> unpatchify
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.final_mod = nn.Linear(hidden, 2 * hidden)   # gamma, beta
        nn.init.zeros_(self.final_mod.weight)
        nn.init.zeros_(self.final_mod.bias)
        self.final_linear = nn.Linear(hidden, patch_size * patch_size * in_channels)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def _condition(self, t, y):
        t_e = timestep_embedding(t, self.hidden)        # (B, H)
        t_e = self.t_embed(t_e)
        if self.use_class_cond and y is not None:
            y_e = self.y_embed(y)
            return t_e + y_e
        return t_e

    def unpatchify(self, x):
        """(B, N, P*P*C)  ->  (B, C, H, W)"""
        B = x.size(0)
        p = self.patch_size
        H = W = self.img_size // p
        x = x.reshape(B, H, W, p, p, self.in_channels)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(B, self.in_channels, H * p, W * p)

    def forward(self, x, t, y=None):
        c = self._condition(t, y)
        x = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            x = blk(x, c)
        gamma, beta = self.final_mod(c).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + gamma) + beta
        x = self.final_linear(x)
        return self.unpatchify(x)
