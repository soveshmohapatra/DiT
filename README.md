# DiT from Scratch

A 3-part "Build in Public" series implementing the Diffusion Transformer (Peebles & Xie, 2023) from scratch in pure PyTorch, and training it on a synthetic 16-class colored-shape dataset.

## Series Overview

1. **Part 1: Diffusion Transformers and adaLN-Zero** -- the architecture, how adaLN-Zero conditioning replaces cross-attention, why zero-init makes early training stable, the inductive-bias tradeoff with U-Net.
2. **Part 2: 250 Lines of PyTorch** -- noise scheduler, PatchEmbed, DiTBlock with adaLN-Zero, full DiT model, DDPM training and sampling loops.
3. **Part 3: Training at Toy Scale, and Why It Matters** -- 42-second training, color conditioning works, shape geometry is blurry; this is exactly what the inductive-bias story predicts at small scale.

## Files

- `diffusion.py` -- DDPM noise schedule (linear betas), forward `q_sample`, reverse `p_sample`, sinusoidal timestep embedding
- `dit.py` -- PatchEmbed, Attention (full no-mask self-attention), DiTBlock (adaLN-Zero), DiT model with class+time conditioning
- `train.py` -- synthetic colored-shape dataset, training loop, sampling, denoising-trajectory visualisation

## Key Results

| Metric | Value |
|--------|-------|
| Total parameters | 323,696 |
| Dataset | 3,200 16×16 RGB images, 16 classes |
| Diffusion steps T | 200 |
| Training | 30 epochs, batch 128, AdamW, lr 5e-4 |
| Training time | 42 seconds on CPU |
| Final noise-pred MSE | 0.1228 |
| Generated quality | Colors correct, shapes blurry but recognisable |

**Key insight:** Inductive biases trade short-term sample efficiency for long-term scaling ceiling. U-Nets win at small data; DiT wins at large data. Our 3,200-example experiment is firmly on the U-Net side of the crossover, which is why the samples are blurry — the architecture is functioning correctly, the data is the bottleneck.

**Why this matters:** Production diffusion in 2024 (SD3, Sora, PixArt-α) all moved to DiT for this reason. At LAION/JFT scale the inductive-bias trade flips. The architecture you choose depends on which side of that crossover you are training on.

## Note on Apple Silicon

We force CPU because the MPS backend has a stride-handling bug in adaLN-Zero's backward pass (the `chunk(6, dim=-1)` produces non-contiguous tensors that PyTorch's MPS backend miscomputes during gradient propagation). CUDA works correctly. The 42-second training time is on CPU; CUDA would be ~5× faster.

## Requirements

- Python 3.10+
- PyTorch
- numpy
- matplotlib

## Usage

```bash
python train.py
```

Outputs: `train.log`, `real_samples.png`, `generated_grid.png`, `denoising_trajectory.png`, `training_curves.png`.
