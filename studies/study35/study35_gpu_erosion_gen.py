#!/usr/bin/env python3
"""Study #35 Stage 1: PyTorch 2.8 CUDA GPU Hydraulic & Thermal Erosion Massif Generator.

Simulates 262,144 Lagrangian water droplets (Beyer 2015) + 36 iterations of Musgrave (1989)
thermal talus relaxation on RTX 4090 to sculpt razor-sharp alpine arêtes, dendritic gullies,
talus scree fans, snow-filled couloirs, and a glacial river valley.

Outputs 1024x1024 heightfields, biome albedo, roughness, normal, and ecological treeline masks
for Blender 4.2 Cycles OptiX (Study #35 Stage 2).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

OUT_DIR = Path(os.environ.get("STUDY35_OUT", "/workspace/outputs/study35"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def gpu_value_noise(grid_n: int, freq: int, seed: int, device: torch.device) -> torch.Tensor:
    """Smooth quintic-interpolated 2D value noise on GPU."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    coarse = torch.rand((1, 1, freq + 2, freq + 2), generator=g, device=device, dtype=torch.float32)
    coords = torch.linspace(0.0, float(freq), grid_n, device=device, dtype=torch.float32)
    iy = torch.floor(coords).long()
    ix = torch.floor(coords).long()
    fy = coords - iy.float()
    fx = coords - ix.float()
    # Quintic fade: 6t^5 - 15t^4 + 10t^3
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)

    c = coarse[0, 0]
    y0 = iy[:, None]
    x0 = ix[None, :]
    n00 = c[y0, x0]
    n01 = c[y0, x0 + 1]
    n10 = c[y0 + 1, x0]
    n11 = c[y0 + 1, x0 + 1]
    nx0 = n00 * (1.0 - ux[None, :]) + n01 * ux[None, :]
    nx1 = n10 * (1.0 - ux[None, :]) + n11 * ux[None, :]
    return nx0 * (1.0 - uy[:, None]) + nx1 * uy[:, None]


def build_initial_massif(n: int, device: torch.device) -> torch.Tensor:
    """Build a dramatic glacial U-valley leading into a colossal Matterhorn-like alpine massif."""
    y = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)[:, None]
    x = torch.linspace(-1.0, 1.0, n, device=device, dtype=torch.float32)[None, :]

    # Winding glacial river centerline: gently curves from foreground (y=0) toward far valley (y=0.72)
    river_x = 0.14 * torch.sin(y * 5.2 - 0.5) + 0.05 * torch.cos(y * 9.3)
    dist_river = torch.abs(x - river_x)

    # U-shaped glacial valley floor + flanking ridges
    valley_width = 0.14 + 0.07 * (1.0 - y)
    u_valley = torch.clamp((dist_river - valley_width * 0.45) / (0.62 - 0.15 * y), 0.0, 1.0)
    u_valley = u_valley * u_valley * (3.0 - 2.0 * u_valley)

    # Colossal far-field alpine amphitheater & towering central Matterhorn peak (y in [0.60, 0.96])
    peak_center = torch.exp(-(((x - 0.02) / 0.30) ** 2 + ((y - 0.84) / 0.19) ** 2))
    peak_shoulder = torch.exp(-(((x + 0.24) / 0.22) ** 2 + ((y - 0.78) / 0.18) ** 2))
    peak_left = torch.exp(-(((x + 0.66) / 0.34) ** 2 + ((y - 0.64) / 0.26) ** 2))
    peak_right = torch.exp(-(((x - 0.68) / 0.34) ** 2 + ((y - 0.62) / 0.26) ** 2))
    mid_left_ridge = torch.exp(-(((x + 0.78) / 0.30) ** 2 + ((y - 0.28) / 0.26) ** 2))
    mid_right_ridge = torch.exp(-(((x - 0.80) / 0.30) ** 2 + ((y - 0.30) / 0.26) ** 2))

    macro = (
        0.040
        + 0.22 * u_valley * (0.45 + 0.60 * y)
        + 0.56 * peak_center
        + 0.32 * peak_shoulder
        + 0.38 * peak_left
        + 0.36 * peak_right
        + 0.19 * mid_left_ridge
        + 0.18 * mid_right_ridge
    )

    # 7-octave ridged multifractal fBM for sharp alpine tectonic folds
    ridged = torch.zeros((n, n), device=device, dtype=torch.float32)
    amp = 0.26
    weight = torch.ones((n, n), device=device, dtype=torch.float32)
    freqs = [4, 8, 16, 32, 64, 128, 220]
    for idx, f in enumerate(freqs):
        vn = gpu_value_noise(n, f, seed=3500 + idx * 71, device=device) * 2.0 - 1.0
        r = 1.0 - torch.abs(vn)
        r = r * r * weight
        weight = torch.clamp(r * 1.85, 0.22, 1.0)
        ridged = ridged + r * amp
        amp *= 0.50

    # Keep river bed low & gently sloped toward foreground (y=0)
    river_carve = torch.exp(-((dist_river / (0.095 + 0.03 * (1.0 - y))) ** 2)) * torch.clamp(
        1.0 - torch.clamp((y - 0.60) / 0.18, 0.0, 1.0), 0.0, 1.0
    )
    h = macro + ridged * (0.28 + 0.85 * macro)
    h = h * (1.0 - 0.78 * river_carve) + (0.032 + 0.055 * y) * river_carve

    # Normalize cleanly to [0.02, 0.96]
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    return 0.02 + 0.94 * h


def run_hydraulic_erosion(
    height: torch.Tensor,
    num_batches: int = 32,
    batch_size: int = 8192,
    max_steps: int = 76,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized Beyer (2015) Lagrangian hydraulic erosion on GPU."""
    assert device is not None
    h = height.clone()
    n = h.shape[0]
    flow_acc = torch.zeros_like(h)
    erosion_acc = torch.zeros_like(h)

    # Precompute radius-2 Gaussian erosion brush offsets (13-point kernel, zero 1px spikes)
    offsets = []
    weights = []
    radius = 2
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            d = math.hypot(dx, dy)
            if d <= float(radius) + 0.05:
                offsets.append((dy, dx))
                weights.append(max(0.0, 1.0 - d / (float(radius) + 0.35)))
    w_sum = sum(weights)
    brush_dy = torch.tensor([o[0] for o in offsets], device=device, dtype=torch.long)
    brush_dx = torch.tensor([o[1] for o in offsets], device=device, dtype=torch.long)
    brush_w = torch.tensor([w / w_sum for w in weights], device=device, dtype=torch.float32)

    inertia = 0.24
    min_slope = 0.006
    capacity_factor = 7.2
    erode_speed = 0.30
    deposit_speed = 0.28
    evaporate_speed = 0.017
    gravity = 4.2

    g = torch.Generator(device=device)
    g.manual_seed(409035)
    flat_h = h.view(-1)
    flat_flow = flow_acc.view(-1)
    flat_erode = erosion_acc.view(-1)

    for _batch in range(num_batches):
        # Spawn droplets across interior [3, n-4]
        px = 3.0 + torch.rand(batch_size, generator=g, device=device) * float(n - 7)
        py = 3.0 + torch.rand(batch_size, generator=g, device=device) * float(n - 7)
        dx = torch.zeros(batch_size, device=device)
        dy = torch.zeros(batch_size, device=device)
        vel = torch.ones(batch_size, device=device)
        water = torch.ones(batch_size, device=device)
        sed = torch.zeros(batch_size, device=device)
        alive = torch.ones(batch_size, device=device, dtype=torch.bool)

        for _step in range(max_steps):
            ix = torch.floor(px).long().clamp(2, n - 4)
            iy = torch.floor(py).long().clamp(2, n - 4)
            fx = (px - ix.float()).clamp(0.0, 1.0)
            fy = (py - iy.float()).clamp(0.0, 1.0)

            i00 = iy * n + ix
            i01 = i00 + 1
            i10 = i00 + n
            i11 = i10 + 1

            h00 = flat_h[i00]
            h01 = flat_h[i01]
            h10 = flat_h[i10]
            h11 = flat_h[i11]

            gx = (h01 - h00) * (1.0 - fy) + (h11 - h10) * fy
            gy = (h10 - h00) * (1.0 - fx) + (h11 - h01) * fx
            h_old = (
                h00 * (1.0 - fx) * (1.0 - fy)
                + h01 * fx * (1.0 - fy)
                + h10 * (1.0 - fx) * fy
                + h11 * fx * fy
            )

            dx = dx * inertia - gx * (1.0 - inertia)
            dy = dy * inertia - gy * (1.0 - inertia)
            norm = torch.sqrt(dx * dx + dy * dy)
            tiny = norm < 1e-6
            if tiny.any():
                ang = torch.rand(batch_size, generator=g, device=device) * (2.0 * math.pi)
                dx = torch.where(tiny, torch.cos(ang), dx / (norm + 1e-8))
                dy = torch.where(tiny, torch.sin(ang), dy / (norm + 1e-8))
            else:
                dx = dx / norm
                dy = dy / norm

            nx = px + dx
            ny = py + dy
            in_bounds = (nx >= 3.0) & (nx <= float(n - 4)) & (ny >= 3.0) & (ny <= float(n - 4))
            alive = alive & in_bounds
            if not alive.any():
                break

            nx_c = nx.clamp(2.0, float(n - 4))
            ny_c = ny.clamp(2.0, float(n - 4))
            nix = torch.floor(nx_c).long()
            niy = torch.floor(ny_c).long()
            nfx = (nx_c - nix.float()).clamp(0.0, 1.0)
            nfy = (ny_c - niy.float()).clamp(0.0, 1.0)

            ni00 = niy * n + nix
            h_new = (
                flat_h[ni00] * (1.0 - nfx) * (1.0 - nfy)
                + flat_h[ni00 + 1] * nfx * (1.0 - nfy)
                + flat_h[ni00 + n] * (1.0 - nfx) * nfy
                + flat_h[ni00 + n + 1] * nfx * nfy
            )
            dh = h_new - h_old
            cap = torch.clamp(-dh, min=min_slope) * vel * water * capacity_factor

            alive_f = alive.float()
            do_dep = (sed > cap) | (dh > 0.0)
            dep_amt = torch.where(
                dh > 0.0,
                torch.minimum(dh, sed),
                (sed - cap) * deposit_speed,
            )
            dep_amt = torch.where(do_dep, dep_amt, torch.zeros_like(dep_amt)) * alive_f

            erode_amt = torch.minimum((cap - sed) * erode_speed, torch.clamp(-dh, min=0.0) * 0.98)
            erode_amt = torch.where(~do_dep, erode_amt, torch.zeros_like(erode_amt)) * alive_f

            # Scatter-add deposition onto 4 bilinear corners
            w00 = (1.0 - fx) * (1.0 - fy)
            w01 = fx * (1.0 - fy)
            w10 = (1.0 - fx) * fy
            w11 = fx * fy
            flat_h.index_add_(0, i00, dep_amt * w00)
            flat_h.index_add_(0, i01, dep_amt * w01)
            flat_h.index_add_(0, i10, dep_amt * w10)
            flat_h.index_add_(0, i11, dep_amt * w11)

            # Scatter-subtract erosion via smooth 13-point brush
            # Stronger erosion carving for crisp dendritic alpine gullies & arêtes
            erode_scaled = erode_amt * 0.32
            for k in range(len(offsets)):
                idx_k = (iy + brush_dy[k]) * n + (ix + brush_dx[k])
                flat_h.index_add_(0, idx_k, -erode_scaled * brush_w[k])

            flat_flow.index_add_(0, i00, water * alive_f)
            flat_erode.index_add_(0, i00, (erode_scaled - dep_amt * 0.22))

            sed = torch.clamp(sed + erode_amt - dep_amt, min=0.0)
            vel = torch.sqrt(torch.clamp(vel * vel + (-dh) * gravity, min=0.01, max=36.0))
            water = water * (1.0 - evaporate_speed)
            px = nx_c
            py = ny_c

    return h, flow_acc, erosion_acc


def run_thermal_erosion(height: torch.Tensor, iterations: int = 36) -> torch.Tensor:
    """Musgrave (1989) 8-neighbor thermal talus relaxation for crisp cliff faces + scree fans."""
    h = height.clone()
    talus = 0.0052  # angle of repose threshold per grid cell
    rate = 0.24
    shifts = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    inv_dist = [1.0, 1.0, 1.0, 1.0, 0.7071, 0.7071, 0.7071, 0.7071]

    for _ in range(iterations):
        delta = torch.zeros_like(h)
        for (sy, sx), idist in zip(shifts, inv_dist):
            nb = torch.roll(h, shifts=(sy, sx), dims=(0, 1))
            diff = (h - nb) * idist
            excess = torch.clamp(diff - talus, min=0.0)
            # Material moves out of higher cell and into lower cell (symmetric conservation)
            move = excess * (rate / 8.0)
            delta -= move
            delta += torch.roll(move, shifts=(-sy, -sx), dims=(0, 1))
        # Freeze border
        delta[0, :] = 0.0
        delta[-1, :] = 0.0
        delta[:, 0] = 0.0
        delta[:, -1] = 0.0
        h = h + delta
    return h


def compute_laplacian_energy(arr: np.ndarray) -> float:
    """Quantitative high-frequency ridge & gully detail energy."""
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.mean(lap * lap))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Study 35 Stage 1] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    n_sim = 512
    n_out = 1024

    h_init = build_initial_massif(n_sim, device)
    h_eroded, flow_raw, erosion_raw = run_hydraulic_erosion(
        h_init, num_batches=44, batch_size=8192, max_steps=82, device=device
    )
    h_final = run_thermal_erosion(h_eroded, iterations=32)

    # Upsample to 1024x1024 bicubic + micro rock cleavage on exposed cliffs
    def up1024(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            t[None, None, :, :], size=(n_out, n_out), mode="bicubic", align_corners=False
        )[0, 0]

    h_hi = up1024(h_final)
    flow_hi = up1024(torch.log1p(flow_raw.clamp(min=0.0)))
    flow_hi = (flow_hi - flow_hi.min()) / (flow_hi.max() - flow_hi.min() + 1e-8)
    erode_hi = up1024(erosion_raw)

    # Compute gradients & slope on 1024x1024
    gy, gx = torch.gradient(h_hi)
    slope_raw = torch.sqrt(gx * gx + gy * gy) * 180.0
    slope = torch.clamp(slope_raw, 0.0, 1.0)

    # Add fine aperiodic alpine granite fracture cleavage on steep rock slopes (ZERO periodic zebra stripes!)
    cleave_1 = gpu_value_noise(n_out, 64, seed=9101, device=device) * 2.0 - 1.0
    cleave_2 = gpu_value_noise(n_out, 160, seed=9102, device=device) * 2.0 - 1.0
    cleave_3 = gpu_value_noise(n_out, 320, seed=9103, device=device) * 2.0 - 1.0
    rock_fracture = (1.0 - torch.abs(cleave_1)) * 0.55 + (1.0 - torch.abs(cleave_2)) * 0.30 + (1.0 - torch.abs(cleave_3)) * 0.15
    h_hi = h_hi + (0.0042 * (rock_fracture - 0.5) + 0.0018 * cleave_3) * torch.clamp(
        (slope - 0.22) / 0.50, 0.0, 1.0
    )
    h_hi = (h_hi - h_hi.min()) / (h_hi.max() - h_hi.min() + 1e-8)

    # Recompute final slope & aspect
    gy, gx = torch.gradient(h_hi)
    slope = torch.clamp(torch.sqrt(gx * gx + gy * gy) * 190.0, 0.0, 1.0)
    # Sun-facing aspect modulation (dramatic cross-light from right-side +X)
    sun_aspect = torch.clamp((-gx * 0.85 + gy * 0.52) * 140.0 + 0.5, 0.0, 1.0)

    # Geological biome albedo synthesis (linear -> sRGB saved PNG)
    macro_var = gpu_value_noise(n_out, 20, seed=7701, device=device)
    micro_var = gpu_value_noise(n_out, 160, seed=7702, device=device)

    # Base color layers (RGB in [0, 1])
    # 1. Fractured dark Alpine granite / slate cliff (high-contrast real Dolomite rock, zero zebra bands!)
    rock_dark = torch.tensor([0.085, 0.092, 0.105], device=device)[:, None, None]
    rock_light = torch.tensor([0.28, 0.27, 0.255], device=device)[:, None, None]
    rock_mix = torch.clamp(rock_fracture * 0.72 + macro_var * 0.28, 0.0, 1.0)
    rock_col = rock_dark * (1.0 - rock_mix[None]) + rock_light * rock_mix[None] * (0.78 + 0.34 * micro_var[None])

    # 2. Crushed talus scree apron
    scree_col = torch.tensor([0.34, 0.32, 0.29], device=device)[:, None, None] * (
        0.82 + 0.32 * micro_var[None]
    )

    # 3. Sub-alpine meadow / pine-needle floor / tundra heather
    meadow_green = torch.tensor([0.11, 0.18, 0.075], device=device)[:, None, None]
    tundra_ochre = torch.tensor([0.24, 0.21, 0.11], device=device)[:, None, None]
    meadow_col = meadow_green * (1.0 - macro_var[None] * 0.55) + tundra_ochre * (
        macro_var[None] * 0.55
    )
    meadow_col = meadow_col * (0.80 + 0.35 * micro_var[None])

    # 4. Glacial river cobbles & wet mineral silt
    river_col = torch.tensor([0.12, 0.14, 0.145], device=device)[:, None, None] * (
        0.75 + 0.45 * micro_var[None]
    )

    # 5. Crisp alpine snowpack & wind-packed snow couloirs
    snow_sun = torch.tensor([0.92, 0.94, 0.97], device=device)[:, None, None]
    snow_shade = torch.tensor([0.74, 0.82, 0.92], device=device)[:, None, None]
    snow_col = snow_shade * (1.0 - 0.55 * sun_aspect[None]) + snow_sun * (0.55 * sun_aspect[None])

    # Physically motivated ecological masks
    rock_mask = torch.clamp((slope - 0.34) / 0.24, 0.0, 1.0)
    scree_mask = torch.clamp((slope - 0.22) / 0.18, 0.0, 1.0) * (1.0 - rock_mask) * torch.clamp(
        (h_hi - 0.26) / 0.22, 0.0, 1.0
    )
    river_mask = torch.clamp((0.125 - h_hi) / 0.055, 0.0, 1.0) * torch.clamp(
        (0.32 - slope) / 0.20, 0.0, 1.0
    )

    # Snow accumulates on high elevations (h > 0.44) where slope isn't vertical,
    # AND fills shaded hydraulic gullies/couloirs (flow_hi > 0.28) to create razor-sharp dark-rock vs white-snow contrast!
    snow_line = 0.46 + 0.05 * macro_var - 0.12 * flow_hi - 0.04 * (1.0 - sun_aspect)
    snow_mask = torch.clamp((h_hi - snow_line) / 0.065, 0.0, 1.0) * torch.clamp(
        (0.62 - slope) / 0.16, 0.0, 1.0
    )

    # Composite albedo
    albedo = meadow_col * (1.0 - scree_mask[None]) + scree_col * scree_mask[None]
    albedo = albedo * (1.0 - rock_mask[None]) + rock_col * rock_mask[None]
    albedo = albedo * (1.0 - river_mask[None]) + river_col * river_mask[None]
    # Darken hydraulic gully crevices slightly for natural ambient occlusion
    gully_ao = 1.0 - 0.28 * torch.clamp((flow_hi - 0.35) / 0.65, 0.0, 1.0) * (1.0 - snow_mask)
    albedo = albedo * gully_ao[None]
    albedo = albedo * (1.0 - snow_mask[None]) + snow_col * snow_mask[None]
    albedo = torch.clamp(albedo, 0.0, 1.0)

    # Roughness map: wet river cobbles glossy (0.22), snow sparkling (0.42), granite (0.72), meadow (0.88)
    rough = 0.86 * (1.0 - rock_mask) + 0.70 * rock_mask
    rough = rough * (1.0 - snow_mask) + 0.42 * snow_mask
    rough = rough * (1.0 - river_mask) + 0.24 * river_mask
    rough = torch.clamp(rough + (micro_var - 0.5) * 0.08, 0.16, 0.96)

    # Ecological conifer treeline mask: sub-alpine valley & flanks (0.11 < h < 0.44, slope < 0.36, not snow/river)
    tree_mask = (
        torch.clamp((h_hi - 0.105) / 0.04, 0.0, 1.0)
        * torch.clamp((0.44 - h_hi) / 0.07, 0.0, 1.0)
        * torch.clamp((0.36 - slope) / 0.14, 0.0, 1.0)
        * (1.0 - snow_mask)
        * (1.0 - river_mask)
    )

    # Convert to numpy and save outputs
    h_np = h_hi.detach().cpu().numpy().astype(np.float32)
    h_init_np = up1024(h_init).detach().cpu().numpy().astype(np.float32)
    flow_np = flow_hi.detach().cpu().numpy().astype(np.float32)
    slope_np = slope.detach().cpu().numpy().astype(np.float32)
    tree_np = tree_mask.detach().cpu().numpy().astype(np.float32)
    albedo_np = (
        np.power(albedo.permute(1, 2, 0).detach().cpu().numpy(), 1.0 / 2.2) * 255.0
    ).clip(0, 255).astype(np.uint8)
    rough_np = (rough.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

    np.save(OUT_DIR / "eroded_height.npy", h_np)
    np.save(OUT_DIR / "tree_mask.npy", tree_np)

    h16 = (h_np * 65535.0).clip(0, 65535).astype(np.uint16)
    Image.fromarray(h16).save(OUT_DIR / "eroded_height_16bit.png")
    Image.fromarray(albedo_np, mode="RGB").save(OUT_DIR / "eroded_biome_albedo.png")
    Image.fromarray(rough_np, mode="L").save(OUT_DIR / "eroded_roughness.png")
    Image.fromarray((flow_np * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(
        OUT_DIR / "eroded_flow.png"
    )
    Image.fromarray((slope_np * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(
        OUT_DIR / "eroded_slope.png"
    )
    Image.fromarray((tree_np * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(
        OUT_DIR / "tree_mask.png"
    )

    lap_before = compute_laplacian_energy(h_init_np)
    lap_after = compute_laplacian_energy(h_np)
    elapsed = time.time() - t0
    stats = {
        "device": str(device),
        "droplets": 44 * 8192,
        "thermal_iterations": 32,
        "output_resolution": n_out,
        "elapsed_sec": round(elapsed, 2),
        "laplacian_energy_before": lap_before,
        "laplacian_energy_after": lap_after,
        "ridge_gully_detail_gain": round(lap_after / (lap_before + 1e-12), 2),
        "snow_coverage_pct": round(float(snow_mask.mean().item() * 100.0), 2),
        "treeline_coverage_pct": round(float((tree_mask > 0.25).float().mean().item() * 100.0), 2),
        "mean_slope": round(float(slope.mean().item()), 4),
    }
    (OUT_DIR / "erosion_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[Study 35 Stage 1] Complete:", json.dumps(stats))


if __name__ == "__main__":
    main()
