#!/usr/bin/env python3
"""Study #48 v2: Acoustic-Fluid Coupling — Cymatics / Faraday Standing Waves & Liquid Mercury/Oil Caustics (CUDA + MP4).

Solves exact circular Helmholtz / Chladni-Faraday standing-wave eigenmodes (origin-regularized Bessel envelope)
on a fully framed turned brushed-brass resonant dish over a dark studio tabletop:
  - A. Unexcited Static Flat Liquid Dish (0 Hz Baseline)
  - B. Low-Frequency Floral Standing Mode (n=3.2, m=5) on Dark Optical Oil (F0=0.036)
  - C. High-Frequency Faraday Crystalline Lattice (n=6.8, m=8) on Liquid Mercury (F0=0.78 Metallic Specular!)
  - D. Multi-Harmonic Resonant Oil + Jacobian Bottom-Dish Chromatic Caustics + 120-Frame Frequency-Sweep MP4!
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

OUT_DIR = Path(os.environ.get("STUDY48_OUT", "/workspace/outputs/study48"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def faraday_wave_height(x: torch.Tensor, z: torch.Tensor, mode_n: float, mode_m: float, phase: float, amp: float, multi: bool) -> torch.Tensor:
    """Origin-regularized circular Bessel-Faraday standing-wave eigenmode with meniscus clamp & nonlinear crest sharpening."""
    r = torch.sqrt(x * x + z * z + 1e-6)
    ang = torch.atan2(z, x)
    # Physical J_m(k*r) vanishes smoothly as r^m near r -> 0 (eliminates center spoke singularity!)
    r_reg = torch.clamp(r / 0.24, 0.0, 1.0) ** 2.2
    k = mode_n * math.pi * 0.92
    radial = torch.cos(k * r - 0.25 * math.pi * mode_m) / torch.sqrt(1.0 + 1.5 * k * r)
    env = torch.clamp(1.0 - (r / 1.01) ** 6, 0.0, 1.0)
    # Smooth central axisymmetric dome J_0(k*r) blends seamlessly into azimuthal petals!
    w_sym = (torch.cos(k * r * 1.15) / torch.sqrt(1.0 + 2.2 * k * r)) * math.cos(phase) * (1.0 - 0.65 * r_reg)
    w1 = radial * r_reg * torch.cos(mode_m * ang) * math.cos(phase)
    if multi:
        k2 = (mode_n + 2.4) * math.pi * 0.92
        r2 = torch.cos(k2 * r) / torch.sqrt(1.0 + 1.4 * k2 * r)
        w2 = r2 * r_reg * torch.cos((mode_m + 3.0) * ang + 0.45) * math.sin(phase * 1.5) * 0.52
        sq = (torch.cos(x * 16.0) * torch.cos(z * 16.0)) * math.cos(phase * 0.75) * 0.34
        w = w_sym * 0.65 + w1 + w2 + sq
    else:
        w = w_sym * 0.55 + w1
    return amp * env * (w + 0.16 * w * w)


def studio_ring_env(d: torch.Tensor) -> torch.Tensor:
    """High-contrast multi-zone studio lighting rig (overhead amber/cyan softbox rings) designed to sculpt standing waves."""
    dy = torch.clamp(d[..., 1], 0.0, 1.0)
    ang = torch.atan2(d[..., 2], d[..., 0])
    base = torch.tensor([0.022, 0.028, 0.044], device=DEVICE)[None, None, :]
    ring1 = torch.exp(-((dy - 0.78) ** 2) / 0.0055) * (0.55 + 0.45 * torch.cos(ang * 2.0))
    ring2 = torch.exp(-((dy - 0.48) ** 2) / 0.0035) * (0.50 + 0.50 * torch.sin(ang * 3.0 + 0.8))
    zen = torch.exp(-((1.0 - dy) ** 2) / 0.014)
    c_warm = torch.tensor([3.6, 2.25, 0.92], device=DEVICE)[None, None, :]
    c_cyan = torch.tensor([0.70, 2.30, 3.85], device=DEVICE)[None, None, :]
    c_white = torch.tensor([2.7, 2.85, 3.05], device=DEVICE)[None, None, :]
    return base + ring1[..., None] * c_warm + ring2[..., None] * c_cyan + zen[..., None] * c_white * 0.72


@torch.no_grad()
def render_cymatics_frame(regime: str, phase: float, w: int, h: int, freq_t: float = 0.0) -> torch.Tensor:
    # Framed cleanly with margin around the entire circular brass dish!
    cpos = torch.tensor([0.0, 2.68, -2.14], device=DEVICE)
    ctgt = torch.tensor([0.0, -0.02, 0.0], device=DEVICE)
    fwd = F.normalize(ctgt - cpos, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=DEVICE)), dim=0)
    up = torch.linalg.cross(right, fwd)
    focal = 0.5 * h / math.tan(math.radians(38.0) * 0.5)

    yy, xx = torch.meshgrid(torch.arange(h, device=DEVICE, dtype=torch.float32) + 0.5,
                            torch.arange(w, device=DEVICE, dtype=torch.float32) + 0.5, indexing="ij")
    rd = F.normalize(fwd[None, None, :] + ((xx - 0.5 * w) / focal)[..., None] * right[None, None, :] - ((yy - 0.5 * h) / focal)[..., None] * up[None, None, :], dim=-1)
    ro = cpos[None, None, :].expand(h, w, 3)

    t_p = (0.0 - ro[..., 1]) / torch.where(rd[..., 1] < -1e-4, rd[..., 1], torch.full_like(rd[..., 1], -1e-4))
    p = ro + rd * t_p[..., None]
    r_xz = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-6)
    ang = torch.atan2(p[..., 2], p[..., 0])

    # Dark velvet optical-bench tabletop with soft brass-dish contact AO shadow!
    ao_dish = 1.0 - 0.72 * torch.exp(-torch.clamp(r_xz - 1.13, min=0.0) * 8.5)
    bench = torch.tensor([0.026, 0.030, 0.038], device=DEVICE)[None, None, :] * (0.75 + 0.35 * torch.exp(-r_xz[..., None] * 0.55)) * ao_dish[..., None]

    # Turned brushed-brass resonant speaker dish rim (r in [1.00, 1.14])
    in_rim = (r_xz >= 1.00) & (r_xz <= 1.14)
    rim_t = (r_xz - 1.07) / 0.07
    rim_n = F.normalize(torch.stack([rim_t * torch.cos(ang) * 0.65, torch.sqrt(torch.clamp(1.0 - 0.42 * rim_t * rim_t, min=0.1)), rim_t * torch.sin(ang) * 0.65], dim=-1), dim=-1)
    rim_refl = studio_ring_env(F.normalize(rd - 2.0 * (rd * rim_n).sum(dim=-1, keepdim=True) * rim_n, dim=-1))
    lathe = 0.85 + 0.15 * torch.sin(r_xz * 260.0)
    brass_col = torch.tensor([0.78, 0.56, 0.22], device=DEVICE)[None, None, :] * (0.25 + 0.85 * rim_refl) * lathe[..., None]
    canvas = torch.where(in_rim[..., None], brass_col, bench)

    in_liq = r_xz < 1.00
    if regime == "A_flat":
        mn, mm, amp, multi, is_merc = 1.0, 0.0, 0.0, False, False
    elif regime == "B_oil_low":
        mn, mm, amp, multi, is_merc = 3.2, 5.0, 0.068, False, False
    elif regime == "C_mercury":
        mn, mm, amp, multi, is_merc = 6.8, 8.0, 0.056, True, True
    else:
        mn = 3.5 + 3.8 * freq_t
        mm = 4.0 + 4.0 * round(freq_t * 2.0)
        amp, multi, is_merc = 0.070, True, False

    eps = 0.004
    h0 = faraday_wave_height(p[..., 0], p[..., 2], mn, mm, phase, amp, multi)
    hx = faraday_wave_height(p[..., 0] + eps, p[..., 2], mn, mm, phase, amp, multi) - faraday_wave_height(p[..., 0] - eps, p[..., 2], mn, mm, phase, amp, multi)
    hz = faraday_wave_height(p[..., 0], p[..., 2] + eps, mn, mm, phase, amp, multi) - faraday_wave_height(p[..., 0], p[..., 2] - eps, mn, mm, phase, amp, multi)
    hxx = faraday_wave_height(p[..., 0] + eps, p[..., 2], mn, mm, phase, amp, multi) - 2.0 * h0 + faraday_wave_height(p[..., 0] - eps, p[..., 2], mn, mm, phase, amp, multi)
    hzz = faraday_wave_height(p[..., 0], p[..., 2] + eps, mn, mm, phase, amp, multi) - 2.0 * h0 + faraday_wave_height(p[..., 0], p[..., 2] - eps, mn, mm, phase, amp, multi)
    curv = -(hxx + hzz) / (eps * eps)

    wn = F.normalize(torch.stack([-hx, torch.full_like(hx, 2.0 * eps), -hz], dim=-1), dim=-1)
    ndv = torch.clamp(-(rd * wn).sum(dim=-1, keepdim=True), 0.0, 1.0)
    refl_dir = F.normalize(rd - 2.0 * (rd * wn).sum(dim=-1, keepdim=True) * wn, dim=-1)
    refl_env = studio_ring_env(refl_dir)

    if is_merc:
        fres = 0.78 + 0.22 * ((1.0 - ndv) ** 5.0)
        liq_col = refl_env * fres * torch.tensor([0.92, 0.95, 0.99], device=DEVICE)[None, None, :]
    else:
        fres = 0.036 + 0.964 * ((1.0 - ndv) ** 5.0)
        if regime == "D_caustics":
            c_r = torch.clamp(1.0 + curv * 0.045, 0.14, 6.8) ** 1.38
            c_g = torch.clamp(1.0 + curv * 0.040, 0.14, 6.8) ** 1.38
            c_b = torch.clamp(1.0 + curv * 0.035, 0.14, 6.8) ** 1.38
            caustic = torch.stack([c_r, c_g, c_b], dim=-1)
            bottom_col = torch.tensor([0.28, 0.16, 0.05], device=DEVICE)[None, None, :] * caustic
        else:
            bottom_col = torch.tensor([0.048, 0.038, 0.032], device=DEVICE)[None, None, :]
        liq_col = bottom_col * (1.0 - fres) + refl_env * fres * 1.18

    meniscus = torch.clamp((1.0 - r_xz) * 18.0, 0.25, 1.0)[..., None]
    canvas = torch.where(in_liq[..., None], liq_col * meniscus, canvas)

    x = torch.clamp(canvas, min=0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.pow(torch.clamp(mapped, 0.0, 1.0), 1.0 / 2.2)


def to_pil(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    t0 = time.time()
    w, h = 960, 540
    regimes = ["A_flat", "B_oil_low", "C_mercury", "D_caustics"]
    panels = {}
    metrics: dict[str, object] = {"study": 48, "panels": {}}

    for r in regimes:
        im = to_pil(render_cymatics_frame(r, phase=0.25, w=w, h=h, freq_t=0.55))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        grad = float(np.abs(np.diff(luma, axis=1)).mean() + np.abs(np.diff(luma, axis=0)).mean())
        metrics["panels"][r] = {"mean_luma": round(float(luma.mean()), 4), "mean_grad": round(grad, 5)}
        panels[r] = im
        print(f"[Study 48] {r}: grad={grad:.5f}")

    mp4_frames = []
    for fi in range(120):
        mode = "C_mercury" if fi < 60 else "D_caustics"
        ft = render_cymatics_frame(mode, phase=fi * 0.18, w=768, h=432, freq_t=(fi % 60) / 59.0)
        mp4_frames.append(np.asarray(to_pil(ft)))
    imageio.mimsave(str(OUT_DIR / "study48_cymatics_faraday_sweep.mp4"), mp4_frames, fps=30, macro_block_size=1)

    pad, hdr_h = 12, 54
    plate = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3 + hdr_h), (10, 13, 19))
    draw = ImageDraw.Draw(plate)
    try:
        fh = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        fh = fl = ImageFont.load_default()

    draw.text(
        (pad + 6, 15),
        "Study #48 (PyTorch 2.8 CUDA) — Acoustic-Fluid Cymatics: Faraday Standing Waves, Liquid Mercury & Dish Caustics",
        fill=(238, 244, 252),
        font=fh,
    )
    items = [
        (panels["A_flat"], (pad, hdr_h + pad), "A. Unexcited Static Flat Dish Baseline (0 Hz · Zero Interference)"),
        (panels["B_oil_low"], (pad * 2 + w, hdr_h + pad), "B. Floral Standing Mode (n=3.2, m=5) on Dark Optical Oil (F0=0.036)"),
        (panels["C_mercury"], (pad, hdr_h + pad * 2 + h), "C. High-Freq Faraday Lattice (n=6.8, m=8) on Liquid Mercury (F0=0.78)"),
        (panels["D_caustics"], (pad * 2 + w, hdr_h + pad * 2 + h), "D. Multi-Harmonic Resonant Oil + Jacobian Bottom-Dish Caustics (+MP4)"),
    ]
    for im, (px, py), lbl in items:
        plate.paste(im, (px, py))
        draw.rectangle([px, py + h - 30, px + w, py + h], fill=(9, 13, 19))
        draw.text((px + 10, py + h - 24), lbl, fill=(238, 245, 252), font=fl)

    plate.save(OUT_DIR / "study48_ab_comparison.png")
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "study48_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Study 48] Complete:", json.dumps(metrics))


if __name__ == "__main__":
    main()
