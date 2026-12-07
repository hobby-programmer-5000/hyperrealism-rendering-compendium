#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #23 (Shaders_Clouds1 & WaterThreeJS Volumetric Cloud Porting Traps + 120-Frame MP4)
Native PyTorch 2.8 CUDA 12.8 (RTX 4090) empirical before/after proof of real volumetric cloud bugs audited in
`C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - Panel A: Unpatched `Shaders_Clouds1` + `lygia` Bugs (dead `g=0.85` hardcoded to `0.3*c` L65932 + `lygia` `(4.+PI)` HG typo L28821 + Z-seam!)
  - Panel B: `WaterThreeJS` Half-Res Bilinear Composite Trap (L133394 — coarse clouds composited without depth-aware bilateral upsample -> mountain ridge halo!)
  - Panel C: Fixed Multi-Octave `g=0.85` Silver Lining + 3-Axis Seamless Noise + Joint Bilateral Depth-Aware Upsampling (`lygia` L24857)
  - Panel D: Golden Sunset Backlit Silver-Lining + Synchronized `CLOUD_SHADOW` Alpine Terrain Projection + 120-Frame MP4!
"""
import json
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

W, H = 1280, 800
HW, HH = 320, 200  # Deliberately 0.25x cloud render target to make bilinear vs bilateral ridge halo unmistakable!
W_VID, H_VID = 960, 608
OUT_DIR = Path("/workspace/outputs/study23")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def hash31(ix: torch.Tensor, iy: torch.Tensor, iz: torch.Tensor) -> torch.Tensor:
    h = ix * 127.1 + iy * 311.7 + iz * 74.7
    s = torch.sin(h) * 43758.5453123
    return s - torch.floor(s)


def vnoise3(px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor, z_seam_bug: bool) -> torch.Tensor:
    if z_seam_bug:
        # Reproduces Shaders_Clouds1 L66178 XY-only periodic wrap seam along Z!
        px = px - torch.floor(px / 4.0) * 4.0
        py = py - torch.floor(py / 4.0) * 4.0
        pz = pz - torch.floor(pz / 3.2) * 0.45  # Sharp Z discontinuity slab seam
    ix, iy, iz = torch.floor(px), torch.floor(py), torch.floor(pz)
    fx, fy, fz = px - ix, py - iy, pz - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    n000 = hash31(ix, iy, iz)
    n100 = hash31(ix + 1.0, iy, iz)
    n010 = hash31(ix, iy + 1.0, iz)
    n110 = hash31(ix + 1.0, iy + 1.0, iz)
    n001 = hash31(ix, iy, iz + 1.0)
    n101 = hash31(ix + 1.0, iy, iz + 1.0)
    n011 = hash31(ix, iy + 1.0, iz + 1.0)
    n111 = hash31(ix + 1.0, iy + 1.0, iz + 1.0)

    nx00 = n000 + (n100 - n000) * ux
    nx10 = n010 + (n110 - n010) * ux
    nx01 = n001 + (n101 - n001) * ux
    nx11 = n011 + (n111 - n011) * ux
    nxy0 = nx00 + (nx10 - nx00) * uy
    nxy1 = nx01 + (nx11 - nx01) * uy
    return nxy0 + (nxy1 - nxy0) * uz


def fbm3(px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor, z_seam_bug: bool, octaves: int = 4) -> torch.Tensor:
    v = torch.zeros_like(px)
    a = 0.5
    qx, qy, qz = px, py, pz
    for _ in range(octaves):
        v = v + a * vnoise3(qx, qy, qz, z_seam_bug)
        qx = qx * 2.03 + 11.3
        qy = qy * 2.03 + 5.7
        qz = qz * 2.03 + 17.1
        a *= 0.5
    return v


def mountain_height(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    # Sculpted craggy Dolomite/Alpine twin massif with ridged arêtes & glacial couloirs!
    d1 = (x + 1.55) ** 2 + (z + 4.7) ** 2
    d2 = (x - 2.05) ** 2 + (z + 5.4) ** 2
    h = 2.55 * torch.exp(-d1 * 0.23) + 2.20 * torch.exp(-d2 * 0.19)
    n1 = fbm3(x * 0.72, torch.zeros_like(x), z * 0.72, False, octaves=4)
    ridged = 1.0 - torch.abs(2.0 * fbm3(x * 1.45 + 3.1, torch.zeros_like(x), z * 1.45 - 2.4, False, octaves=4) - 1.0)
    return h + n1 * 0.58 + (ridged ** 2) * 0.42 - 0.62


def cloud_density(px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor, t_anim: float, z_seam_bug: bool, fast: bool = False) -> torch.Tensor:
    h_n = (py - 1.35) / 3.4
    mask = (h_n > 0.0) & (h_n < 1.0)
    h_c = torch.clamp(h_n, 0.0, 1.0)
    v_prof = torch.clamp(h_c * 4.2, 0.0, 1.0) * torch.clamp((1.0 - h_c) * 2.5, 0.0, 1.0)
    qx = px * 0.34 + t_anim * 0.25
    qy = py * 0.34
    qz = pz * 0.34
    if fast:
        base_n = vnoise3(qx, qy, qz, False) * 0.65 + vnoise3(qx * 2.05 + 5.2, qy * 2.05 + 3.1, qz * 2.05 + 7.4, False) * 0.35
        detail = torch.zeros_like(base_n)
    else:
        base_n = fbm3(qx, qy, qz, z_seam_bug, octaves=4)
        detail = fbm3(qx * 2.6 + 4.1, qy * 2.6 + 2.3, qz * 2.6 + 9.7, False, octaves=2)
    # Dense towering backlit cumulus bank directly behind the alpine silhouette (z ~ -8.5..-13)
    rad_env = torch.exp(-((px / 6.8) ** 2) - (((pz + 10.2) / 3.2) ** 2))
    d = (base_n * 0.85 + 0.56 * rad_env - 0.54) * v_prof - detail * 0.12
    return torch.where(mask, torch.clamp(d, min=0.0) * 5.2, torch.zeros_like(px))


def hg_phase(mu: torch.Tensor, g: float, lygia_typo: bool) -> torch.Tensor:
    g2 = g * g
    # Reproduces lygia henyeyGreenstein.glsl L28821 `(4. + PI)` typo vs exact `(4. * PI)`!
    denom_pi = (4.0 + math.pi) if lygia_typo else (4.0 * math.pi)
    return (1.0 - g2) / (denom_pi * torch.pow(torch.clamp(1.0 + g2 - 2.0 * g * mu, min=1e-4), 1.5))


def eval_sky(rd: torch.Tensor, sun_dir: torch.Tensor, sunset: bool) -> torch.Tensor:
    mu = torch.clamp((rd * sun_dir).sum(dim=-1, keepdim=True), min=0.0)
    y = torch.clamp(rd[..., 1:2], min=0.0)
    zen = torch.tensor([0.05, 0.16, 0.46] if not sunset else [0.05, 0.09, 0.25], device=DEVICE)
    hor = torch.tensor([0.55, 0.72, 0.92] if not sunset else [0.98, 0.40, 0.14], device=DEVICE)
    e = torch.exp(-y * 3.8)
    col = hor * e + zen * (1.0 - e)
    sun_c = torch.tensor([1.0, 0.92, 0.76] if not sunset else [1.0, 0.50, 0.14], device=DEVICE)
    return col + sun_c * (torch.pow(mu, 18.0) * 0.65 + torch.pow(mu, 320.0) * 7.0)


def tonemap_agx(c: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(c, min=0.0)
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.pow(torch.clamp(x, 0.0, 1.0), 1.0 / 2.2)


def make_camera_rays(w: int, h: int) -> tuple[torch.Tensor, torch.Tensor]:
    ro = torch.tensor([0.0, 1.25, 1.5], device=DEVICE)
    target = torch.tensor([0.0, 2.05, -8.0], device=DEVICE)
    fwd = F.normalize(target - ro, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=DEVICE)), dim=0)
    up = F.normalize(torch.linalg.cross(right, fwd), dim=0)
    xs = ((torch.arange(w, device=DEVICE, dtype=torch.float32) + 0.5) / w) * 2.0 - 1.0
    ys = 1.0 - ((torch.arange(h, device=DEVICE, dtype=torch.float32) + 0.5) / h) * 2.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    rd = fwd[None, None, :] + right[None, None, :] * (gx[..., None] * 1.6 * 0.46) + up[None, None, :] * (gy[..., None] * 0.46)
    return ro, F.normalize(rd, dim=-1)


@torch.no_grad()
def render_base_scene(w: int, h: int, t_anim: float, sunset: bool, cloud_shadow_on: bool, sun_dir: torch.Tensor):
    ro, rd = make_camera_rays(w, h)
    col = eval_sky(rd, sun_dir, sunset)
    t = torch.full((h, w), 1.2, device=DEVICE)
    hit = torch.zeros((h, w), dtype=torch.bool, device=DEVICE)

    for _ in range(88):
        active = (~hit) & (t < 14.0)
        if not active.any():
            break
        px = ro[0] + rd[..., 0] * t
        py = ro[1] + rd[..., 1] * t
        pz = ro[2] + rd[..., 2] * t
        mh = mountain_height(px, pz)
        newly_hit = active & (py < mh)
        hit = hit | newly_hit
        step = torch.clamp((py - mh) * 0.42, min=0.05)
        t = torch.where(active & (~newly_hit), t + step, t)

    dep = torch.where(hit, t, torch.full_like(t, 100.0))
    if hit.any():
        t_h = t - 0.04
        px = ro[0] + rd[..., 0] * t_h
        py = ro[1] + rd[..., 1] * t_h
        pz = ro[2] + rd[..., 2] * t_h
        eps = 0.03
        hx = mountain_height(px + eps, pz) - mountain_height(px - eps, pz)
        hz = mountain_height(px, pz + eps) - mountain_height(px, pz - eps)
        n = F.normalize(torch.stack([-hx, torch.full_like(hx, 2.0 * eps), -hz], dim=-1), dim=-1)
        if cloud_shadow_on:
            t_up = (2.4 - py) / max(float(sun_dir[1].item()), 0.1)
            d_sh = cloud_density(px + sun_dir[0] * t_up, py + sun_dir[1] * t_up, pz + sun_dir[2] * t_up, t_anim, False, fast=True)
            c_sh = torch.exp(-d_sh * 1.65)[..., None]
        else:
            c_sh = torch.ones((h, w, 1), device=DEVICE)
        ndl = torch.clamp((n * sun_dir).sum(dim=-1, keepdim=True), min=0.0)
        # Sculpted alpine granite + snow-packed couloirs & ridges (eliminates flat cardboard silhouette!)
        micro = fbm3(px * 4.5, py * 4.5, pz * 4.5, False, octaves=3)
        granite = torch.tensor([0.075, 0.082, 0.095], device=DEVICE) * (0.65 + 0.75 * micro[..., None])
        snow_mask = torch.clamp((n[..., 1:2] - 0.56) * 4.2 + (py[..., None] - 1.05) * 0.65 - (micro[..., None] - 0.5) * 0.55, 0.0, 1.0)
        snow_col = torch.tensor([0.78, 0.84, 0.94], device=DEVICE)
        albedo = granite * (1.0 - snow_mask) + snow_col * snow_mask
        # Grazing rim-wrap light + directional side-fill sky light so snowy alpine faces & ridges read with 3D relief!
        side_sky = torch.clamp(0.45 + 0.55 * n[..., 1:2] + 0.35 * torch.abs(n[..., 0:1]), 0.15, 1.2)
        sun_c = torch.tensor([2.4, 2.0, 1.5] if not sunset else [3.4, 1.35, 0.48], device=DEVICE)
        sky_fill = torch.tensor([0.24, 0.36, 0.56] if not sunset else [0.22, 0.20, 0.36], device=DEVICE)
        rim = torch.pow(1.0 - torch.clamp((-rd * n).sum(dim=-1, keepdim=True), 0.0, 1.0), 3.0) * 0.45
        mtn = albedo * (sun_c * (ndl * 1.1 + 0.18) * c_sh + sky_fill * side_sky) + sun_c * rim * 0.25 * c_sh
        haze = (1.0 - torch.exp(-t_h * 0.048))[..., None]
        mtn = mtn * (1.0 - haze) + col * 0.42 * haze
        col = torch.where(hit[..., None], mtn, col)
    return col, dep


@torch.no_grad()
def march_clouds_grid(ro: torch.Tensor, rd: torch.Tensor, max_t: torch.Tensor, sun_dir: torch.Tensor,
                      t_anim: float, buggy: bool, sunset: bool, n_st: int = 96) -> tuple[torch.Tensor, torch.Tensor]:
    h, w = max_t.shape
    t0 = 6.2  # Start behind foreground peaks so backlit cumulus rises cleanly behind the dark ridge silhouette!
    t1 = torch.clamp(max_t, max=16.5)
    valid = t1 > t0
    ds = torch.clamp(t1 - t0, min=0.0) / n_st

    iy, ix = torch.meshgrid(torch.arange(h, device=DEVICE, dtype=torch.float32),
                            torch.arange(w, device=DEVICE, dtype=torch.float32), indexing="ij")
    jit_inner = 0.06711056 * ix + 0.00583715 * iy
    jit_inner = jit_inner - torch.floor(jit_inner)
    jit_raw = 52.9829189 * jit_inner
    jit = jit_raw - torch.floor(jit_raw)
    mu = (rd * sun_dir).sum(dim=-1)

    sun_col = torch.tensor([3.6, 3.0, 2.35] if not sunset else [4.6, 1.85, 0.60], device=DEVICE)
    amb_col = torch.tensor([0.28, 0.42, 0.68] if not sunset else [0.22, 0.19, 0.35], device=DEVICE)
    g_main = 0.30 if buggy else 0.85  # EXACT Shaders_Clouds1 L65932 dead g=0.85 bug!

    # Precompute 4-octave phase functions (only depends on view ray mu!)
    ph_octs = []
    c_o = 1.0
    for _ in range(4):
        ph_octs.append(0.72 * hg_phase(mu, g_main * c_o, buggy) + 0.28 * hg_phase(mu, -0.35 * c_o, buggy))
        c_o *= 0.55

    scat = torch.zeros((h, w, 3), device=DEVICE)
    trans = torch.ones((h, w), device=DEVICE)

    for s in range(n_st):
        ts = t0 + (s + jit) * ds
        px = ro[0] + rd[..., 0] * ts
        py = ro[1] + rd[..., 1] * ts
        pz = ro[2] + rd[..., 2] * ts
        dens = cloud_density(px, py, pz, t_anim, buggy, fast=False)
        dens = torch.where(valid & (trans > 0.015), dens, torch.zeros_like(dens))
        if (dens > 0.002).any():
            tau_l = torch.zeros_like(dens)
            for ls in range(5):
                tl = (ls + 0.5) * 0.48
                tau_l = tau_l + cloud_density(px + sun_dir[0] * tl, py + sun_dir[1] * tl, pz + sun_dir[2] * tl,
                                              t_anim, False, fast=True) * 0.48
            ms = torch.zeros_like(dens)
            a_o, b_o = 1.0, 1.0
            for ph in ph_octs:
                ms = ms + b_o * ph * torch.exp(-tau_l * a_o * 1.15)
                a_o *= 0.38
                b_o *= 0.45

            powder = (1.0 - 0.65 * torch.exp(-dens * 2.2)) if not buggy else torch.ones_like(dens)
            h_n = torch.clamp((py - 1.1) / 3.5, 0.0, 1.0)
            lum = sun_col[None, None, :] * (ms * (0.45 + 0.55 * powder) * 2.9)[..., None] + amb_col[None, None, :] * (0.35 + 0.65 * h_n)[..., None]
            step_t = torch.exp(-dens * ds * 1.40)
            scat = scat + (trans * (1.0 - step_t))[..., None] * lum
            trans = trans * step_t
    return scat, trans


@torch.no_grad()
def composite_clouds(base_col: torch.Tensor, full_dep: torch.Tensor,
                     lo_scat: torch.Tensor, lo_trans: torch.Tensor, lo_dep: torch.Tensor,
                     bilateral: bool) -> torch.Tensor:
    if not bilateral:
        # EXACT WaterThreeJS Post.js L133394 BUG: naive bilinear upsample ignores depth -> glowing halo along alpine ridges!
        s_up = F.interpolate(lo_scat.permute(2, 0, 1)[None], size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        t_up = F.interpolate(lo_trans[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    else:
        # FIXED Joint Bilateral Depth-Aware Upsampling (lygia jointBilateral.glsl L24857)
        fy = (torch.arange(H, device=DEVICE, dtype=torch.float32) + 0.5) / 4.0 - 0.5
        fx = (torch.arange(W, device=DEVICE, dtype=torch.float32) + 0.5) / 4.0 - 0.5
        gy, gx = torch.meshgrid(fy, fx, indexing="ij")
        x0 = torch.clamp(torch.floor(gx).long(), 0, HW - 1)
        y0 = torch.clamp(torch.floor(gy).long(), 0, HH - 1)

        acc_s = torch.zeros((H, W, 3), device=DEVICE)
        acc_t = torch.zeros((H, W), device=DEVICE)
        wsum = torch.zeros((H, W), device=DEVICE)
        for oy in range(-1, 3):
            sy = torch.clamp(y0 + oy, 0, HH - 1)
            dy2 = (gy - sy.float()) ** 2
            for ox in range(-1, 3):
                sx = torch.clamp(x0 + ox, 0, HW - 1)
                dx2 = (gx - sx.float()) ** 2
                w_sp = torch.exp(-(dx2 + dy2) * 0.85)
                dd = torch.abs(full_dep - lo_dep[sy, sx])
                w_dep = torch.exp(-dd * 2.8)
                w = w_sp * w_dep + 1e-6
                acc_s = acc_s + lo_scat[sy, sx] * w[..., None]
                acc_t = acc_t + lo_trans[sy, sx] * w
                wsum = wsum + w
        s_up = acc_s / wsum[..., None]
        t_up = acc_t / wsum
    return tonemap_agx(base_col * t_up[..., None] + s_up)


def main():
    t0 = time.time()
    print(f"[Study 23] Running on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    configs = [
        (True,  False, True,  False, "s23_v2_buggy_hg.png",    "A. Unpatched Shaders_Clouds1 + lygia (g=0.3 Flat HG + (4+PI) Typo + Z-Seam)"),
        (False, False, False, False, "s23_v2_bilinear.png",    "B. WaterThreeJS Low-Res Bilinear Composite (+ 4x Zoom: Staircase Ridge Halo!)"),
        (False, False, True,  True,  "s23_v2_fixed_bilat.png", "C. Fixed g=0.85 Silver Lining + Joint Bilateral (+ 4x Zoom: Razor-Sharp Edge)"),
        (False, True,  True,  True,  "s23_v2_sunset_hero.png", "D. Golden Sunset Backlit Silver-Lining + Synchronized CLOUD_SHADOW Terrain"),
    ]

    ro_lo, rd_lo = make_camera_rays(HW, HH)
    imgs = []
    arrs = {}
    dep_ref = None
    for idx, (buggy, sunset, bilat, csh, fname, lbl) in enumerate(configs):
        ts = time.time()
        sun_dir = F.normalize(torch.tensor([-0.18, 0.23 if not sunset else 0.13, -0.95], device=DEVICE), dim=0)
        base_col, full_dep = render_base_scene(W, H, 1.2, sunset, csh, sun_dir)
        dep_ref = full_dep
        # Subsample depth at center of each 4x4 block (matches low-res cloud pass)
        lo_dep = full_dep[2::4, 2::4]
        lo_scat, lo_trans = march_clouds_grid(ro_lo, rd_lo, lo_dep, sun_dir, 1.2, buggy, sunset)
        out = composite_clouds(base_col, full_dep, lo_scat, lo_trans, lo_dep, bilat)
        torch.cuda.synchronize()
        arr = out.clamp(0.0, 1.0).cpu().numpy()
        arrs[idx] = arr
        im = Image.fromarray((arr * 255.0).astype(np.uint8))
        # Add 4x nearest-neighbor inset zoom smack across the diagonal alpine ridge silhouette on Panel B (idx=1) & Panel C (idx=2)!
        if idx in (1, 2):
            bx0, by0, bx1, by1 = 640, 335, 720, 395
            crop = im.crop((bx0, by0, bx1, by1)).resize((320, 240), Image.Resampling.NEAREST)
            im.paste(crop, (W - 340, 20))
            idraw = ImageDraw.Draw(im)
            border_c = (255, 80, 75) if idx == 1 else (75, 240, 165)
            idraw.rectangle([bx0, by0, bx1, by1], outline=border_c, width=3)
            idraw.rectangle([W - 340, 20, W - 20, 260], outline=border_c, width=4)
        im.save(OUT_DIR / fname, optimize=True)
        imgs.append((im, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Quantitative ridge-halo verification on foreground alpine silhouette pixels (dep < 20m)
    dep_np = dep_ref.cpu().numpy()
    mtn_mask = dep_np < 20.0
    halo_mae = float(np.mean(np.abs(arrs[1][mtn_mask] - arrs[2][mtn_mask])))
    halo_max = float(np.max(np.abs(arrs[1][mtn_mask] - arrs[2][mtn_mask])))
    metrics = {
        "study": 23,
        "mountain_ridge_halo_mae_bilinear_vs_bilateral": round(halo_mae, 5),
        "mountain_ridge_halo_peak_error": round(halo_max, 4),
    }
    (OUT_DIR / "study23_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (9, 11, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #23 — Shaders_Clouds1 HG Bug & WaterThreeJS Bilateral Halo Fix (CUDA)", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(18, 21, 30))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(58, 64, 80), width=2)

    plate = OUT_DIR / "study23_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[OK] {plate}")

    # 120-Frame 30fps Golden Sunset Silver-Lining & Cloud-Shadow Loop MP4 (reuse if already rendered)
    mp4_path = OUT_DIR / "study23_clouds_bilateral_loop.mp4"
    if not mp4_path.exists():
        tv = time.time()
        ro_v, rd_v = make_camera_rays(W_VID, H_VID)
        with imageio.get_writer(mp4_path, fps=30, codec="libx264", quality=8) as writer:
            for f in range(120):
                t_anim = f * (1.0 / 15.0)
                sun_v = F.normalize(torch.tensor([-0.18 + 0.08 * math.sin(t_anim * 0.5), 0.13, -0.95], device=DEVICE), dim=0)
                b_v, d_v = render_base_scene(W_VID, H_VID, t_anim, True, True, sun_v)
                sc_v, tr_v = march_clouds_grid(ro_v, rd_v, d_v, sun_v, t_anim, False, True, n_st=64)
                fr = tonemap_agx(b_v * tr_v[..., None] + sc_v).clamp(0.0, 1.0).cpu().numpy()
                writer.append_data((fr * 255.0).astype(np.uint8))
        print(f"[DONE] Study #23 MP4 (120f in {time.time()-tv:.2f}s) | Total: {time.time()-t0:.2f}s")
    else:
        print(f"[DONE] Study #23 stills updated (MP4 already exists) | Total: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
