"""
DDPM Noise Schedule and Loss — Pure PyTorch
============================================
The classical Ho et al. (2020) variance schedule, the closed-form forward
process q(x_t | x_0), and the standard noise-prediction loss.

q(x_t | x_0) = N(x_t;  sqrt(alpha_bar_t) x_0,  (1 - alpha_bar_t) I)
            =>  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps

Training: sample t, sample eps, compute x_t, ask model to predict eps,
          take MSE against eps. That is the whole training loss.

Sampling (DDPM, ancestral): start from x_T ~ N(0, I) and iterate
          x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_pred) + sigma_t * z
"""

import math
import torch


def linear_beta_schedule(T: int, beta_start: float = 1e-4, beta_end: float = 0.02):
    return torch.linspace(beta_start, beta_end, T)


class DiffusionScheduler:
    """
    Caches the standard precomputed quantities used in DDPM training/sampling.
    All buffers have shape (T,) and are indexed by timestep.
    """

    def __init__(self, T: int = 200, device: str = "cpu"):
        betas = linear_beta_schedule(T)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        # For the q(x_{t-1} | x_t, x_0) posterior used in sampling:
        alpha_bars_prev = torch.cat([torch.ones(1), alpha_bars[:-1]])

        self.T = T
        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alpha_bars = alpha_bars.to(device)
        self.alpha_bars_prev = alpha_bars_prev.to(device)
        self.sqrt_alpha_bars = torch.sqrt(alpha_bars).to(device)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - alpha_bars).to(device)
        # posterior variance: beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        self.posterior_var = (betas * (1.0 - alpha_bars_prev) /
                              (1.0 - alpha_bars)).to(device)

    # ----- forward (training) -----
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor):
        """Single-shot noise application: x_t = sqrt(alpha_bar_t) x0 + sqrt(1-alpha_bar_t) eps."""
        sqrt_ab = self.sqrt_alpha_bars[t].reshape(-1, 1, 1, 1)
        sqrt_omab = self.sqrt_one_minus_alpha_bars[t].reshape(-1, 1, 1, 1)
        return sqrt_ab * x0 + sqrt_omab * eps

    # ----- reverse (sampling) -----
    @torch.no_grad()
    def p_sample(self, model, x_t: torch.Tensor, t_idx: int, y=None):
        """One ancestral-sampling step from x_t to x_{t-1}."""
        t = torch.full((x_t.size(0),), t_idx, dtype=torch.long, device=x_t.device)
        eps_pred = model(x_t, t, y) if y is not None else model(x_t, t)

        beta_t = self.betas[t_idx]
        alpha_t = self.alphas[t_idx]
        sqrt_omab = self.sqrt_one_minus_alpha_bars[t_idx]
        # Posterior mean of x_{t-1} given x_t and the predicted eps
        mean = (1.0 / torch.sqrt(alpha_t)) * (
            x_t - (beta_t / sqrt_omab) * eps_pred
        )
        if t_idx > 0:
            noise = torch.randn_like(x_t)
            var = self.posterior_var[t_idx]
            return mean + torch.sqrt(var) * noise
        return mean

    @torch.no_grad()
    def sample(self, model, shape, y=None, device="cpu"):
        """Iterative ancestral sample from x_T ~ N(0, I) all the way to x_0."""
        x = torch.randn(shape, device=device)
        for t_idx in reversed(range(self.T)):
            x = self.p_sample(model, x, t_idx, y=y)
        return x


# ---------------------------------------------------------------------------
def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10_000):
    """
    Sinusoidal timestep embedding (the same one used by DDPM and ViT-time).
    t: (B,) long.  Returns (B, dim).
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=t.device) / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    embed = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        embed = torch.cat([embed, torch.zeros_like(embed[:, :1])], dim=-1)
    return embed
