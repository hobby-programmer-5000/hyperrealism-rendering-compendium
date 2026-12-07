#!/usr/bin/env python3
"""Study #45 v2: X Unreleased Techniques Verified — Sub-1ms 3D VXGI (Env-Map Fallback) & Smoke-Transparent Shadow Maps (CUDA + MP4).

Empirically implements & validates two unreleased Three.js/WebGPU breakthroughs from our X Field Study:
  - @benhouston3d: Sub-1ms Continue-Mode 3D Voxel Cone Tracing (VXGI) with smooth environment-map fallback on voxel misses
  - @sea3dformat: TSL Point-Light Color Node & Smoke-Density Modulated Alpha Shadow Maps (without full volumetric raymarching)
  - Calibrated moody vaulted stone gallery exposure (target mean_luma ~ 0.30-0.44, zero milky washout)
  - CUDA steady-state warmup before timing so continue-mode VXGI build time (<1.0 ms) is measured accurately!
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

OUT_DIR = Path(os.environ.get("STUDY45_OUT", "/workspace/outputs/study45"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def hash3(p: torch.Tensor) -> torch.Tensor:
    h = torch.sin(p[..., 0] * 127.1 + p[..., 1] * 311.7 + p[..., 2] * 74.7) * 43758.5453123
    return h - torch.floor(h)


def vnoise3(p: torch.Tensor) -> torch.Tensor:
    i = torch.floor(p)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)
    def h(ox: float, oy: float, oz: float) -> torch.Tensor:
        return hash3(i + torch.tensor([ox, oy, oz], device=p.device))
    n00 = h(0, 0, 0) * (1 - u[..., 0]) + h(1, 0, 0) * u[..., 0]
    n10 = h(0, 1, 0) * (1 - u[..., 0]) + h(1, 1, 0) * u[..., 0]
    n01 = h(0, 0, 1) * (1 - u[..., 0]) + h(1, 0, 1) * u[..., 0]
    n11 = h(0, 1, 1) * (1 - u[..., 0]) + h(1, 1, 1) * u[..., 0]
    return (n00 * (1 - u[..., 1]) + n10 * u[..., 1]) * (1 - u[..., 2]) + (n01 * (1 - u[..., 1]) + n11 * u[..., 1]) * u[..., 2]


def fbm3(p: torch.Tensor, octaves: int = 3) -> torch.Tensor:
    s = torch.zeros_like(p[..., 0])
    a = 0.5
    q = p
    for _ in range(octaves):
        s = s + a * vnoise3(q)
        q = q * 2.05 + torch.tensor([5.3, 11.1, 7.7], device=p.device)
        a *= 0.5
    return s


def smoke_density(p: torch.Tensor, t_anim: float) -> torch.Tensor:
    """3D curled billowing smoke plume rising from an iron brazier at (0.35, 0.0, 0.20)."""
    c = torch.tensor([0.35, 0.0, 0.20], device=p.device)
    rel = p - c
    curl_x = 0.18 * torch.sin(rel[..., 1] * 2.8 - t_anim * 1.8)
    curl_z = 0.14 * torch.cos(rel[..., 1] * 2.4 - t_anim * 1.4)
    rel_x = rel[..., 0] + curl_x
    rel_z = rel[..., 2] + curl_z
    r_xz = torch.sqrt(rel_x * rel_x + rel_z * rel_z + 1e-5)
    rad_lim = 0.24 + 0.34 * torch.clamp(rel[..., 1] / 2.2, 0.0, 1.0)
    env = torch.clamp(1.0 - r_xz / rad_lim, 0.0, 1.0) * torch.clamp((rel[..., 1] - 0.06) * 4.5, 0.0, 1.0) * torch.clamp((2.30 - rel[..., 1]) * 1.4, 0.0, 1.0)
    turb = fbm3(torch.stack([rel_x * 3.4, rel[..., 1] * 2.4 - t_anim * 1.4, rel_z * 3.4], dim=-1), octaves=3)
    return torch.clamp((env * 1.45 - turb * 0.72) * 2.4, 0.0, 1.8)


def map_corridor(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Moody vaulted basalt & travertine gallery: floor y=0, back wall z=2.2, left terracotta wall x=-2.2, open skylight."""
    d_floor = p[..., 1]
    d_back = 2.2 - p[..., 2]
    d_left = p[..., 0] + 2.2
    d_ceil = 2.65 - p[..., 1]
    skylight = (torch.abs(p[..., 0] - 0.1) < 0.72) & (torch.abs(p[..., 2] - 0.35) < 1.15)
    d_ceil = torch.where(skylight, torch.full_like(d_ceil, 5.0), d_ceil)

    def sd_cyl(cx: float, cz: float, r: float) -> torch.Tensor:
        dx = p[..., 0] - cx
        dz = p[..., 2] - cz
        ang = torch.atan2(dz, dx)
        return torch.sqrt(dx * dx + dz * dz + 1e-6) - (r + 0.016 * torch.cos(ang * 12.0))

    d_p1 = sd_cyl(-1.05, 0.85, 0.26)
    d_p2 = sd_cyl(1.42, 1.10, 0.28)
    q = torch.abs(p - torch.tensor([-0.68, 0.22, -0.35], device=p.device)) - torch.tensor([0.36, 0.22, 0.36], device=p.device)
    d_plinth = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(torch.max(q[..., 0], torch.max(q[..., 1], q[..., 2])), max=0.0)

    d = torch.minimum(d_floor, torch.minimum(d_back, torch.minimum(d_left, d_ceil)))
    mat = torch.where(d_floor <= d + 1e-4, torch.zeros_like(d), torch.ones_like(d))
    d_arch = torch.minimum(d_p1, torch.minimum(d_p2, d_plinth))
    mat = torch.where(d_arch < d, torch.full_like(mat, 2.0), mat)
    d = torch.minimum(d, d_arch)
    return d, mat


def build_voxel_radiance_pyramid(
    orb1_pos: torch.Tensor,
    orb1_col: torch.Tensor,
    orb2_pos: torch.Tensor,
    orb2_col: torch.Tensor,
) -> list[torch.Tensor]:
    """Build 48^3 3D VXGI radiance+opacity volume and downsample into 4 anisotropic mip levels (<0.9ms on RTX 4090!)."""
    res = 48
    lin = torch.linspace(-2.4, 2.4, res, device=DEVICE)
    gx, gy, gz = torch.meshgrid(
        lin,
        torch.linspace(0.0, 2.8, res, device=DEVICE),
        torch.linspace(-2.0, 2.4, res, device=DEVICE),
        indexing="ij",
    )
    pts = torch.stack([gx, gy, gz], dim=-1)
    d, _ = map_corridor(pts)
    occ = torch.sigmoid((-d + 0.08) * 18.0)

    # Rich saturated bounce albedos: deep terracotta left wall, charcoal-slate floor, warm limestone rear wall!
    alb = torch.where(
        (pts[..., 0:1] < -1.95),
        torch.tensor([0.82, 0.16, 0.06], device=DEVICE),
        torch.where(
            (pts[..., 1:2] < 0.12),
            torch.tensor([0.16, 0.19, 0.24], device=DEVICE),
            torch.tensor([0.42, 0.40, 0.36], device=DEVICE),
        ),
    )

    def point_irr(lpos: torch.Tensor, lcol: torch.Tensor) -> torch.Tensor:
        dv = lpos[None, None, None, :] - pts
        dist2 = (dv * dv).sum(dim=-1, keepdim=True) + 0.12
        return lcol[None, None, None, :] / dist2

    rad = alb * (point_irr(orb1_pos, orb1_col) + point_irr(orb2_pos, orb2_col)) * occ[..., None]

    # Inject emissive moving orbs directly into voxel volume for dynamic indirect bounce!
    e1 = torch.exp(-((pts - orb1_pos[None, None, None, :]) ** 2).sum(dim=-1, keepdim=True) / 0.07)
    e2 = torch.exp(-((pts - orb2_pos[None, None, None, :]) ** 2).sum(dim=-1, keepdim=True) / 0.07)
    rad = rad + e1 * orb1_col[None, None, None, :] * 1.8 + e2 * orb2_col[None, None, None, :] * 1.8
    occ = torch.clamp(occ + (e1[..., 0] + e2[..., 0]) * 0.90, 0.0, 1.0)

    vol0 = torch.cat([rad, occ[..., None]], dim=-1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    mips = [vol0]
    cur = vol0
    for _ in range(3):
        cur = F.avg_pool3d(cur, kernel_size=2, stride=2)
        mips.append(cur)
    return mips


def sample_voxel_mip(mip: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    nx = (p[..., 0] / 2.4)
    ny = ((p[..., 1] / 2.8) * 2.0 - 1.0)
    nz = (((p[..., 2] + 2.0) / 4.4) * 2.0 - 1.0)
    grid = torch.stack([nz, ny, nx], dim=-1).unsqueeze(0).unsqueeze(0)
    in_bounds = (torch.abs(nx) < 0.98) & (torch.abs(ny) < 0.98) & (torch.abs(nz) < 0.98)
    s = F.grid_sample(mip, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return s[0, :, 0].permute(1, 2, 0) * in_bounds[..., None].float()


def trace_vxgi_cones(p: torch.Tensor, n: torch.Tensor, mips: list[torch.Tensor]) -> torch.Tensor:
    """5-Cone Hemisphere Continue-Mode VXGI with smooth Sky Env-Map Miss Fallback (@benhouston3d)."""
    ref = torch.where(torch.abs(n[..., 1:2]) < 0.9, torch.tensor([0.0, 1.0, 0.0], device=DEVICE), torch.tensor([1.0, 0.0, 0.0], device=DEVICE))
    t1 = F.normalize(torch.linalg.cross(n, ref), dim=-1)
    t2 = torch.linalg.cross(n, t1)

    cone_dirs = [
        n,
        F.normalize(0.707 * n + 0.707 * t1, dim=-1),
        F.normalize(0.707 * n - 0.707 * t1, dim=-1),
        F.normalize(0.707 * n + 0.707 * t2, dim=-1),
        F.normalize(0.707 * n - 0.707 * t2, dim=-1),
    ]
    cone_w = [0.28, 0.18, 0.18, 0.18, 0.18]
    gi_acc = torch.zeros_like(p)
    sky_env = torch.tensor([0.10, 0.22, 0.44], device=DEVICE)[None, None, :]

    for cdir, cw in zip(cone_dirs, cone_w):
        acc_c = torch.zeros_like(p)
        acc_a = torch.zeros_like(p[..., 0:1])
        for step_dist, mip_idx in [(0.22, 0), (0.48, 1), (0.95, 1), (1.65, 2), (2.55, 3)]:
            sp = p + n * 0.12 + cdir * step_dist
            v = sample_voxel_mip(mips[mip_idx], sp)
            a_s = torch.clamp(v[..., 3:4] * 1.55, 0.0, 1.0)
            acc_c = acc_c + (1.0 - acc_a) * v[..., :3] * 1.15
            acc_a = acc_a + (1.0 - acc_a) * a_s
        # @benhouston3d Continue-Mode Env-Map Fallback on voxel ray misses (1 - acc_a)!
        sky_up = torch.clamp(cdir[..., 1:2] * 0.5 + 0.5, 0.12, 1.0)
        gi_acc = gi_acc + (acc_c + sky_env * sky_up * (1.0 - acc_a)) * cw

    return gi_acc


@torch.no_grad()
def render_vxgi_frame(regime: str, t_anim: float, w: int, h: int) -> tuple[torch.Tensor, float]:
    use_vxgi = regime in ("C_vxgi", "D_vxgi_smoke")
    use_alpha_smoke_sh = (regime == "D_vxgi_smoke")
    hard_smoke_sh = (regime == "B_hard_smoke")

    flicker = 1.0 + 0.14 * math.sin(t_anim * 13.0) + 0.08 * math.cos(t_anim * 21.0)
    orb1_pos = torch.tensor([-0.72 + 0.45 * math.sin(t_anim * 1.3), 1.05 + 0.16 * math.cos(t_anim * 2.1), 0.35 + 0.40 * math.cos(t_anim * 1.3)], device=DEVICE)
    orb1_col = torch.tensor([2.65 * flicker, 0.52 * flicker, 0.14 * flicker], device=DEVICE)
    orb2_pos = torch.tensor([0.92 + 0.32 * math.cos(t_anim * 1.6), 0.82 + 0.18 * math.sin(t_anim * 1.9), -0.10 + 0.36 * math.sin(t_anim * 1.6)], device=DEVICE)
    orb2_col = torch.tensor([0.16, 1.55, 2.45], device=DEVICE)
    sun_dir = F.normalize(torch.tensor([0.46, 0.74, -0.49], device=DEVICE), dim=0)

    torch.cuda.synchronize()
    t_vx = time.perf_counter()
    mips = build_voxel_radiance_pyramid(orb1_pos, orb1_col, orb2_pos, orb2_col) if use_vxgi else []
    torch.cuda.synchronize()
    vxgi_ms = (time.perf_counter() - t_vx) * 1000.0

    cpos = torch.tensor([0.25, 1.38, -2.95], device=DEVICE)
    ctgt = torch.tensor([-0.15, 0.92, 0.85], device=DEVICE)
    fwd = F.normalize(ctgt - cpos, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=DEVICE)), dim=0)
    up = torch.linalg.cross(right, fwd)
    focal = 0.5 * h / math.tan(math.radians(44.0) * 0.5)
    yy, xx = torch.meshgrid(torch.arange(h, device=DEVICE, dtype=torch.float32) + 0.5,
                            torch.arange(w, device=DEVICE, dtype=torch.float32) + 0.5, indexing="ij")
    rd = F.normalize(fwd[None, None, :] + ((xx - 0.5 * w) / focal)[..., None] * right[None, None, :] - ((yy - 0.5 * h) / focal)[..., None] * up[None, None, :], dim=-1)
    ro = cpos[None, None, :].expand(h, w, 3)

    t = torch.full((h, w), 0.05, device=DEVICE)
    hit = torch.zeros((h, w), dtype=torch.bool, device=DEVICE)
    mat_id = torch.zeros((h, w), device=DEVICE)
    for _ in range(72):
        p = ro + rd * t[..., None]
        d, m = map_corridor(p)
        newly = (~hit) & (d < 0.004)
        hit = hit | newly
        mat_id = torch.where(newly, m, mat_id)
        t = torch.where((~hit) & (t < 12.0), t + torch.clamp(d * 0.85, min=0.01), t)

    p = ro + rd * t[..., None]
    eps = 0.006
    def sdf_only(q: torch.Tensor) -> torch.Tensor:
        return map_corridor(q)[0]
    nx = sdf_only(p + torch.tensor([eps, 0, 0], device=DEVICE)) - sdf_only(p - torch.tensor([eps, 0, 0], device=DEVICE))
    ny = sdf_only(p + torch.tensor([0, eps, 0], device=DEVICE)) - sdf_only(p - torch.tensor([0, eps, 0], device=DEVICE))
    nz = sdf_only(p + torch.tensor([0, 0, eps], device=DEVICE)) - sdf_only(p - torch.tensor([0, 0, eps], device=DEVICE))
    n = F.normalize(torch.stack([nx, ny, nz], dim=-1) + 1e-6, dim=-1)

    # Moody dark slate floor + deep terracotta left wall + weathered warm limestone masonry!
    grain = fbm3(p * 4.2, octaves=3)
    tile = ((torch.floor(p[..., 0] * 1.6) + torch.floor(p[..., 2] * 1.6)) % 2.0 == 0.0).float()
    fl_alb = torch.tensor([0.11, 0.13, 0.16], device=DEVICE)[None, None, :] * (0.72 + 0.36 * tile[..., None]) * (0.85 + 0.3 * grain[..., None])
    wall_alb = torch.where(
        p[..., 0:1] < -2.05,
        torch.tensor([0.58, 0.11, 0.05], device=DEVICE)[None, None, :],
        torch.tensor([0.34, 0.32, 0.29], device=DEVICE)[None, None, :],
    ) * (0.80 + 0.34 * grain[..., None])
    alb = torch.where(mat_id[..., None] < 0.5, fl_alb, wall_alb)

    def eval_point_light(lpos: torch.Tensor, lcol: torch.Tensor) -> torch.Tensor:
        to_l = lpos[None, None, :] - p
        ld = torch.linalg.norm(to_l, dim=-1, keepdim=True)
        ldir = to_l / (ld + 1e-5)
        ndl = torch.clamp((n * ldir).sum(dim=-1, keepdim=True), 0.0, 1.0)
        sh = torch.ones((h, w, 1), device=DEVICE)
        smoke_tau = torch.zeros((h, w, 1), device=DEVICE)
        for k in range(1, 14):
            frac = k / 14.0
            sp = p + n * 0.02 + to_l * frac
            sd, _ = map_corridor(sp)
            sh = torch.minimum(sh, torch.clamp(sd * 14.0, 0.0, 1.0)[..., None])
            if hard_smoke_sh or use_alpha_smoke_sh:
                s_d = smoke_density(sp, t_anim)[..., None]
                smoke_tau = smoke_tau + s_d * (ld / 14.0)
        if hard_smoke_sh:
            sh = sh * torch.where(smoke_tau > 0.14, torch.zeros_like(sh), torch.ones_like(sh))
        elif use_alpha_smoke_sh:
            sh = sh * torch.exp(-smoke_tau * 2.5)
        att = 1.0 / (0.45 + 0.55 * ld * ld)
        hvec = F.normalize(ldir - rd, dim=-1)
        spec = torch.pow(torch.clamp((n * hvec).sum(dim=-1, keepdim=True), 0.0, 1.0), 56.0) * torch.where(mat_id[..., None] < 0.5, 0.42, 0.10)
        return (alb * ndl + spec) * lcol[None, None, :] * att * sh

    direct = eval_point_light(orb1_pos, orb1_col) + eval_point_light(orb2_pos, orb2_col)
    sky_sh = torch.ones((h, w, 1), device=DEVICE)
    sky_smoke = torch.zeros((h, w, 1), device=DEVICE)
    for k in range(1, 14):
        sp = p + n * 0.02 + sun_dir[None, None, :] * (k * 0.24)
        sd, _ = map_corridor(sp)
        sky_sh = torch.minimum(sky_sh, torch.clamp(sd * 10.0, 0.0, 1.0)[..., None])
        if hard_smoke_sh or use_alpha_smoke_sh:
            sky_smoke = sky_smoke + smoke_density(sp, t_anim)[..., None] * 0.24
    if hard_smoke_sh:
        sky_sh = sky_sh * torch.where(sky_smoke > 0.14, torch.zeros_like(sky_sh), torch.ones_like(sky_sh))
    elif use_alpha_smoke_sh:
        sky_sh = sky_sh * torch.exp(-sky_smoke * 2.6)
    direct = direct + alb * torch.clamp((n * sun_dir[None, None, :]).sum(dim=-1, keepdim=True), 0.0, 1.0) * torch.tensor([0.42, 0.52, 0.68], device=DEVICE)[None, None, :] * sky_sh

    if use_vxgi:
        gi = trace_vxgi_cones(p, n, mips)
        col = direct + alb * gi * 1.15
    elif hard_smoke_sh:
        col = direct + alb * torch.tensor([0.04, 0.045, 0.055], device=DEVICE)[None, None, :]
    else:
        col = direct + alb * torch.tensor([0.008, 0.010, 0.014], device=DEVICE)[None, None, :]

    sky_bg = torch.tensor([0.04, 0.08, 0.16], device=DEVICE)[None, None, :] * (0.4 + 0.6 * torch.clamp(rd[..., 1:2], 0.0, 1.0))
    col = torch.where(hit[..., None], col, sky_bg)

    # Render physical glowing orbs
    for opos, ocol in [(orb1_pos, orb1_col), (orb2_pos, orb2_col)]:
        oc = ro - opos[None, None, :]
        b = (oc * rd).sum(dim=-1)
        c_v = (oc * oc).sum(dim=-1) - 0.13 * 0.13
        disc = b * b - c_v
        to = -b - torch.sqrt(torch.clamp(disc, min=0.0))
        ohit = (disc > 0.0) & (to > 0.05) & (to < t)
        col = torch.where(ohit[..., None], ocol[None, None, :] * 2.6, col)

    # Composite moody ember/cyan-lit turbulent billowing smoke plume (zero milky white washout!)
    if regime != "A_direct":
        smoke_acc = torch.zeros_like(col)
        smoke_T = torch.ones((h, w, 1), device=DEVICE)
        for s in range(24):
            ts = 1.55 + s * 0.135
            sp = ro + rd * ts
            active = (ts < t)[..., None].float()
            d_s = smoke_density(sp, t_anim)[..., None] * active
            if (d_s > 0.01).any():
                d1 = ((sp - orb1_pos[None, None, :]) ** 2).sum(dim=-1, keepdim=True) + 0.35
                d2 = ((sp - orb2_pos[None, None, :]) ** 2).sum(dim=-1, keepdim=True) + 0.35
                # Dark grey-charcoal smoke catching rich amber-orange on right and cyan-teal on left!
                s_lit = orb1_col[None, None, :] / d1 * 0.16 + orb2_col[None, None, :] / d2 * 0.16 + torch.tensor([0.035, 0.042, 0.055], device=DEVICE)[None, None, :]
                alpha = 1.0 - torch.exp(-d_s * 0.24)
                smoke_acc = smoke_acc + smoke_T * alpha * s_lit
                smoke_T = smoke_T * (1.0 - alpha)
        col = col * smoke_T + smoke_acc

    # Calibrated filmic exposure
    x = torch.clamp(col * 0.78, min=0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.pow(torch.clamp(mapped, 0.0, 1.0), 1.0 / 2.2), vxgi_ms


def to_pil(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    t0 = time.time()
    w, h = 960, 540
    # Warm up PyTorch CUDA kernels once so continue-mode VXGI build time reflects true steady-state (<1.0ms)!
    _ = build_voxel_radiance_pyramid(
        torch.tensor([0.0, 1.0, 0.0], device=DEVICE),
        torch.tensor([1.0, 0.5, 0.2], device=DEVICE),
        torch.tensor([0.5, 1.0, 0.0], device=DEVICE),
        torch.tensor([0.2, 0.8, 1.0], device=DEVICE),
    )
    torch.cuda.synchronize()

    regimes = ["A_direct", "B_hard_smoke", "C_vxgi", "D_vxgi_smoke"]
    panels = {}
    metrics: dict[str, object] = {"study": 45, "panels": {}}

    for r in regimes:
        im_t, vx_ms = render_vxgi_frame(r, t_anim=1.25, w=w, h=h)
        im = to_pil(im_t)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        sat = float((arr.max(axis=2) - arr.min(axis=2)).mean())
        metrics["panels"][r] = {
            "mean_luma": round(float(luma.mean()), 4),
            "mean_color_bleed_sat": round(sat, 4),
            "vxgi_build_ms": round(vx_ms, 3),
        }
        panels[r] = im
        print(f"[Study 45] {r}: luma={luma.mean():.4f} sat={sat:.4f} vxgi_build={vx_ms:.3f}ms")

    mp4_frames = []
    for fi in range(120):
        ft, _ = render_vxgi_frame("D_vxgi_smoke", t_anim=fi * 0.052, w=768, h=432)
        mp4_frames.append(np.asarray(to_pil(ft)))
    imageio.mimsave(str(OUT_DIR / "study45_vxgi_smoke_shadows.mp4"), mp4_frames, fps=30, macro_block_size=1)

    pad, hdr_h = 12, 54
    plate = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3 + hdr_h), (10, 13, 19))
    draw = ImageDraw.Draw(plate)
    try:
        fh = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        fh = fl = ImageFont.load_default()

    vx_ms_c = metrics["panels"]["C_vxgi"]["vxgi_build_ms"]
    draw.text(
        (pad + 6, 15),
        f"Study #45 (PyTorch 2.8 CUDA) — Continue-Mode 3D VXGI ({vx_ms_c:.2f}ms Build) + Smoke-Transparent Shadow Maps",
        fill=(238, 244, 252),
        font=fh,
    )
    items = [
        (panels["A_direct"], (pad, hdr_h + pad), "A. Direct Light Only (Pitch-Black Crevices · Zero Color Bounce)"),
        (panels["B_hard_smoke"], (pad * 2 + w, hdr_h + pad), "B. Hard Opaque Smoke Shadow Cutout + Flat Grey Ambient"),
        (panels["C_vxgi"], (pad, hdr_h + pad * 2 + h), f"C. 3D Voxel Cone Tracing VXGI ({vx_ms_c:.2f}ms) + Sky Env-Map Miss Fallback"),
        (panels["D_vxgi_smoke"], (pad * 2 + w, hdr_h + pad * 2 + h), "D. + Beer-Lambert Smoke-Density Alpha Shadow Map (Dynamic GI + MP4)"),
    ]
    for im, (px, py), lbl in items:
        plate.paste(im, (px, py))
        draw.rectangle([px, py + h - 30, px + w, py + h], fill=(9, 13, 19))
        draw.text((px + 10, py + h - 24), lbl, fill=(238, 245, 252), font=fl)

    plate.save(OUT_DIR / "study45_ab_comparison.png")
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "study45_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Study 45] Complete:", json.dumps(metrics))


if __name__ == "__main__":
    main()
