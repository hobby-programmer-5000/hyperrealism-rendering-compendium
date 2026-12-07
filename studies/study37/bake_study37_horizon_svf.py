#!/usr/bin/env python3
"""Study #37 v3 Stage 1: PyTorch 2.8 CUDA Precomputed Horizon Map (Max 1988) & 16-Azimuth SVF AO Baker.

Reads Study #35's 1024x1024 360K-droplet GPU hydraulically eroded heightfield on RTX 4090 and computes:
  - R: Maximum horizon elevation sin(theta) looking East (+X)
  - G: Maximum horizon elevation sin(theta) looking South (+Z / toward camera)
  - B: Maximum horizon elevation sin(theta) looking West (-X)
  - A: Analytical 16-azimuth Sky-View Factor (SVF) Ambient Occlusion [0..1] for rich cobalt valley shadows!
Exports compact 512x512 lossless RGBA PNG for zero-CDN WebGL2 embedding.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

IN_DIR = Path("/workspace/outputs/study35")
OUT_DIR = Path("/workspace/outputs/study37")
OUT_DIR.mkdir(parents=True, exist_ok=True)

WORLD_X = 840.0
WORLD_Z = 840.0
WORLD_Y = 330.0


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h_np = np.load(IN_DIR / "eroded_height.npy").astype(np.float32)  # (1024, 1024)
    h_t = torch.from_numpy(h_np).to(device)[None, None, :, :]
    # Downsample smoothly to 512x512 matching WebGL2 height tex
    h512 = F.interpolate(h_t, size=(512, 512), mode="bilinear", align_corners=False)[0, 0] * WORLD_Y

    n = 512
    cell_m = WORLD_X / (n - 1)
    yy, xx = torch.meshgrid(
        torch.arange(n, device=device, dtype=torch.float32),
        torch.arange(n, device=device, dtype=torch.float32),
        indexing="ij",
    )

    def max_horizon_sin(dx: float, dz: float, steps: int = 88) -> torch.Tensor:
        max_sin = torch.zeros((n, n), device=device, dtype=torch.float32)
        # Exponentially spaced steps from 1 cell to ~280 cells (~460 m reach)
        for i in range(1, steps + 1):
            frac = i / steps
            dist_cells = 1.0 + (frac ** 1.75) * 280.0
            sx = torch.clamp(xx + dx * dist_cells, 0.0, n - 1.0)
            sz = torch.clamp(yy + dz * dist_cells, 0.0, n - 1.0)
            # Normalize to [-1, 1] for grid_sample
            gx = (sx / (n - 1.0)) * 2.0 - 1.0
            gz = (sz / (n - 1.0)) * 2.0 - 1.0
            grid = torch.stack([gx, gz], dim=-1)[None, :, :, :]
            sh = F.grid_sample(h512[None, None, :, :], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            dh = sh - h512
            dist_m = dist_cells * cell_m
            sin_el = dh / torch.sqrt(dh * dh + dist_m * dist_m + 1e-6)
            max_sin = torch.maximum(max_sin, torch.clamp(sin_el, 0.0, 1.0))
        return max_sin

    # 3 primary sunlit azimuths (East +X, South/Fore -Z, West -X) + North for SVF
    hor_e = max_horizon_sin(1.0, 0.0, steps=96)
    hor_s = max_horizon_sin(0.0, -1.0, steps=96)
    hor_w = max_horizon_sin(-1.0, 0.0, steps=96)

    # 16-azimuth analytical Sky-View Factor (SVF) AO: mean over 16 directions of cos^2(horizon_angle) = 1 - sin^2(theta)
    svf_acc = torch.zeros((n, n), device=device, dtype=torch.float32)
    for k in range(16):
        ang = 2.0 * math.pi * k / 16.0
        s_k = max_horizon_sin(math.cos(ang), math.sin(ang), steps=52)
        # Sky-view weight: steeper surrounding ridges darken valley cavities into rich cobalt shadow
        svf_acc += torch.clamp(1.0 - s_k * 1.15, 0.08, 1.0) ** 1.35
    svf = torch.clamp(svf_acc / 16.0, 0.15, 1.0)

    rgba = torch.stack([hor_e, hor_s, hor_w, svf], dim=-1).detach().cpu().numpy()
    rgba_u8 = (rgba * 255.0).clip(0, 255).astype(np.uint8)
    out_path = OUT_DIR / "alpine_horizon_svf_512.png"
    Image.fromarray(rgba_u8, mode="RGBA").save(out_path, optimize=True)
    print(
        f"[Study 37 v3 Baker] Saved {out_path} ({out_path.stat().st_size/1024:.1f} KB) in {time.time()-t0:.2f}s | "
        f"mean SVF={float(svf.mean()):.3f}, mean horE={float(hor_e.mean()):.3f}"
    )


if __name__ == "__main__":
    main()
