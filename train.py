"""
Train DiT on 16x16 Colored-Shape Images
=========================================
Reuses the synthetic dataset from the CLIP series (4 shapes × 4 colors)
but downsampled to 16x16 to keep training time short. Trains a class-
conditional DiT to generate these images from pure noise.

Produces:
    train.log
    real_samples.png       — examples from the training set
    generated_grid.png     — one DiT sample per class, after training
    denoising_trajectory.png — the same noise vector denoised step by step
    training_curves.png
"""

import matplotlib
matplotlib.use("Agg")

import sys
import time
import logging
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from diffusion import DiffusionScheduler
from dit import DiT


# ── reproducibility ──────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── device ───────────────────────────────────────────────────────────────────
# Note: We force CPU on Apple Silicon because the MPS backend has a known
# stride-handling bug that breaks the adaLN modulation backward pass for DiT.
# CUDA works fine if available.
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.FileHandler("train.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ============================================================================
# Synthetic colored-shape dataset (downsampled to 16x16)
# ============================================================================
SHAPES = ["circle", "square", "triangle", "cross"]
COLORS = ["red", "blue", "green", "yellow"]
COLOR_RGB = {
    "red":    (1.0, 0.1, 0.1),
    "blue":   (0.1, 0.3, 1.0),
    "green":  (0.1, 0.9, 0.2),
    "yellow": (1.0, 0.9, 0.1),
}
NUM_CLASSES = len(SHAPES) * len(COLORS)


def draw_shape(img, shape, color_rgb, rng):
    H, W = img.shape[1], img.shape[2]
    cy, cx = rng.integers(4, H - 4), rng.integers(4, W - 4)
    if shape == "circle":
        r = rng.integers(2, 4)
        yy, xx = np.ogrid[:H, :W]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        for c in range(3):
            img[c][mask] = color_rgb[c]
    elif shape == "square":
        s = rng.integers(2, 4)
        for c in range(3):
            img[c, max(0, cy - s):min(H, cy + s), max(0, cx - s):min(W, cx + s)] = color_rgb[c]
    elif shape == "triangle":
        s = rng.integers(2, 4)
        for dy in range(-s, s + 1):
            y = cy + dy
            if y < 0 or y >= H:
                continue
            hw = int(s - abs(dy))
            x0, x1 = max(cx - hw, 0), min(cx + hw + 1, W)
            for c in range(3):
                img[c, y, x0:x1] = color_rgb[c]
    elif shape == "cross":
        arm = rng.integers(2, 4)
        # vertical bar
        for c in range(3):
            img[c, max(0, cy - arm):min(H, cy + arm + 1),
                max(0, cx - 1):min(W, cx + 2)] = color_rgb[c]
            img[c, max(0, cy - 1):min(H, cy + 2),
                max(0, cx - arm):min(W, cx + arm + 1)] = color_rgb[c]


def build_dataset(n_per_class=200, seed=42, size=16):
    rng = np.random.default_rng(seed)
    images, classes = [], []
    for ci, color in enumerate(COLORS):
        for si, shape in enumerate(SHAPES):
            for _ in range(n_per_class):
                img = np.zeros((3, size, size), dtype=np.float32)
                draw_shape(img, shape, COLOR_RGB[color], rng)
                # Add small noise so images aren't pixel-identical, helps training
                img += rng.normal(0, 0.02, size=img.shape).astype(np.float32)
                img = np.clip(img, 0, 1)
                # Normalize to [-1, 1] for diffusion
                images.append(img * 2.0 - 1.0)
                classes.append(ci * len(SHAPES) + si)
    X = torch.tensor(np.stack(images), dtype=torch.float32)
    Y = torch.tensor(classes, dtype=torch.long)
    perm = torch.randperm(X.size(0))
    return X[perm], Y[perm]


def class_label(idx):
    return f"a {COLORS[idx // len(SHAPES)]} {SHAPES[idx % len(SHAPES)]}"


# ============================================================================
# Plotting helpers
# ============================================================================
def to_image(x):
    """Map a single tensor in [-1, 1] -> displayable (H, W, 3) in [0, 1]."""
    return ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()


def plot_grid(images, labels, filename, ncols=4):
    n = len(images)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.0, nrows * 2.1))
    axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(to_image(images[i]))
            ax.set_title(labels[i], fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    log.info(f"Saved {filename}")


def plot_denoising_trajectory(model, scheduler, label, filename, n_steps_shown=8):
    """Show the same noise vector being denoised step by step."""
    model.eval()
    x = torch.randn(1, 3, 16, 16, device=device)
    y = torch.tensor([label], dtype=torch.long, device=device)
    snapshots = []
    indices = np.linspace(scheduler.T - 1, 0, n_steps_shown).astype(int)
    indices_set = set(indices.tolist())
    with torch.no_grad():
        for t_idx in reversed(range(scheduler.T)):
            x = scheduler.p_sample(model, x, t_idx, y=y)
            if t_idx in indices_set:
                snapshots.append((t_idx, x[0].cpu()))
    snapshots.sort(key=lambda kv: -kv[0])  # T -> 0
    fig, axes = plt.subplots(1, len(snapshots), figsize=(len(snapshots) * 1.8, 2.2))
    for ax, (t_idx, img) in zip(axes, snapshots):
        ax.imshow(to_image(img))
        ax.set_title(f"t={t_idx}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Denoising trajectory — class: {class_label(label)}", fontsize=10)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    log.info(f"Saved {filename}")


# ============================================================================
# Main
# ============================================================================
def main():
    log.info("=" * 70)
    log.info("DiT from Scratch — 16-class colored shapes at 16x16")
    log.info("=" * 70)
    log.info(f"Device: {device}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    X, Y = build_dataset(n_per_class=200, size=16, seed=SEED)
    log.info(f"Dataset: {X.size(0)} samples, {NUM_CLASSES} classes, "
             f"image shape {tuple(X.shape[1:])}")
    real_indices = [int((Y == c).nonzero(as_tuple=True)[0][0]) for c in range(NUM_CLASSES)]
    plot_grid([X[i] for i in real_indices],
              [class_label(c) for c in range(NUM_CLASSES)],
              "real_samples.png", ncols=4)

    # ── Model and scheduler ──────────────────────────────────────────────────
    T = 200
    scheduler = DiffusionScheduler(T=T, device=device)
    model = DiT(img_size=16, patch_size=4, in_channels=3,
                hidden=64, n_layers=4, n_heads=4,
                num_classes=NUM_CLASSES, use_class_cond=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model parameters: {n_params:,}")
    log.info(f"Diffusion steps  : {T}")

    # ── Train ───────────────────────────────────────────────────────────────
    EPOCHS = 30
    BATCH = 128
    LR = 5e-4
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    history = []
    t0 = time.time()
    n = X.size(0)
    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        n_batches = 0
        model.train()
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            xb = X[idx].to(device)
            yb = Y[idx].to(device)
            tb = torch.randint(0, T, (xb.size(0),), device=device)
            eps = torch.randn_like(xb)
            x_t = scheduler.q_sample(xb, tb, eps)
            eps_pred = model(x_t, tb, yb)
            loss = F.mse_loss(eps_pred, eps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        sched.step()
        avg = epoch_loss / n_batches
        history.append(avg)
        if epoch % 2 == 0 or epoch == 1:
            log.info(f"Epoch {epoch:2d}/{EPOCHS}  loss={avg:.4f}")
    train_time = time.time() - t0
    log.info(f"Training took {train_time:.1f}s")

    # ── Generate one sample per class ────────────────────────────────────────
    log.info("\n--- Generating one sample per class ---")
    model.eval()
    samples = []
    for c in range(NUM_CLASSES):
        y = torch.tensor([c], dtype=torch.long, device=device)
        img = scheduler.sample(model, (1, 3, 16, 16), y=y, device=device)
        samples.append(img[0].cpu())
    plot_grid(samples, [class_label(c) for c in range(NUM_CLASSES)],
              "generated_grid.png", ncols=4)

    # ── Denoising trajectory for one class ───────────────────────────────────
    plot_denoising_trajectory(model, scheduler, label=0,
                              filename="denoising_trajectory.png",
                              n_steps_shown=8)

    # ── Loss curve ───────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(history, color="#4C72B0", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (noise prediction)")
    ax.set_title("DiT training loss")
    fig.tight_layout()
    fig.savefig("training_curves.png", dpi=150)
    plt.close(fig)
    log.info("Saved training_curves.png")

    # ── Summary ──────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("SUMMARY")
    log.info("=" * 70)
    log.info(f"Parameters     : {n_params:,}")
    log.info(f"Diffusion steps: {T}")
    log.info(f"Training time  : {train_time:.1f}s on {device}")
    log.info(f"Final loss     : {history[-1]:.4f}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
