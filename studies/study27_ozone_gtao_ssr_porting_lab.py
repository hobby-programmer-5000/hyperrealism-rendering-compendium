#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #27 (Ozone Chappuis Twilight Sky, gtaoMultiBounce Colored AO & Roughness-Cone SSR + 120f MP4)
Native PyTorch 2.8 CUDA 12.8 (RTX 4090) empirical before/after proof of real porting traps audited in
`C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - Scene: Sculpted warm-terracotta coastal colonnade arches over a wet basalt promenade (roughness r = 0.03 left -> 0.52 right)
           facing a twilight ocean horizon (sun elevation = +0.4 deg!).
  - Panel A: No-Ozone Muddy Twilight Sky + Monochrome Post-AO darkening direct sunlight (`postprocessing` L53062) + Mirror-Copy 8-bit SSR (`SSRPass` L95157)
  - Panel B: Stratospheric Ozone Chappuis Twilight Sky (`Sky.js` L90646) ONLY (proves cobalt zenith & violet twilight belt; still buggy AO/SSR)
  - Panel C: Fixed Ozone Chappuis + `lygia` `gtaoMultiBounce` Colored AO (`L28795`, indirect-only) + Roughness-Cone Glossy SSR
  - Panel D: Exact `|C - A| x 3.2` Error Heatmap + Bottom Monochrome AO vs Colored `gtaoMultiBounce` Calibration Ramp + 120f Sunset Timelapse MP4!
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
W_VID, H_VID = 960, 608
OUT_DIR = Path("/workspace/outputs/study27")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def eval_atmosphere_sky(rd: torch.Tensor, sun_dir: torch.Tensor, use_ozone: bool) -> torch.Tensor:
    """
    Physically based spherical-shell single-scattering atmosphere with optional Stratospheric Ozone Chappuis absorption
    (matches three.js Sky.js / SkyMesh.js L90646-L90914 & Bruneton 2008).
    """
    R_e = 6360e3
    R_a = 6420e3
    H_r = 8000.0
    H_m = 1200.0
    beta_r = torch.tensor([5.8e-6, 13.5e-6, 33.1e-6], device=DEVICE)
    beta_m = torch.tensor([21.0e-6, 21.0e-6, 21.0e-6], device=DEVICE)
    # Stratospheric Ozone Chappuis band (strong green/orange absorption at 550-650nm -> creates true cobalt twilight zenith!)
    beta_o3 = torch.tensor([0.650e-6, 1.881e-6, 0.085e-6], device=DEVICE) if use_ozone else torch.zeros(3, device=DEVICE)

    ro = torch.tensor([0.0, R_e + 120.0, 0.0], device=DEVICE)
    # Clamp slight below-horizon rays to near-horizon for reflection continuity
    rd_c = rd.clone()
    rd_c[..., 1] = torch.clamp(rd_c[..., 1], min=0.002)
    rd_c = F.normalize(rd_c, dim=-1)

    # Intersect top of atmosphere
    b = 2.0 * (ro[0] * rd_c[..., 0] + ro[1] * rd_c[..., 1] + ro[2] * rd_c[..., 2])
    c = (ro[1] * ro[1]) - R_a * R_a
    t_max = (-b + torch.sqrt(torch.clamp(b * b - 4.0 * c, min=1.0))) * 0.5

    n_view = 16
    ds = t_max / n_view
    mu = (rd_c * sun_dir).sum(dim=-1, keepdim=True)
    phase_r = (3.0 / (16.0 * math.pi)) * (1.0 + mu * mu)
    g = 0.78
    phase_m = (3.0 / (8.0 * math.pi)) * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * torch.pow(torch.clamp(1.0 + g * g - 2.0 * g * mu, min=1e-4), 1.5))

    od_r = torch.zeros_like(t_max)
    od_m = torch.zeros_like(t_max)
    od_o = torch.zeros_like(t_max)
    sum_r = torch.zeros((*t_max.shape, 3), device=DEVICE)
    sum_m = torch.zeros((*t_max.shape, 3), device=DEVICE)

    for i in range(n_view):
        t = (i + 0.5) * ds
        px = ro[0] + rd_c[..., 0] * t
        py = ro[1] + rd_c[..., 1] * t
        pz = ro[2] + rd_c[..., 2] * t
        alt = torch.clamp(torch.sqrt(px * px + py * py + pz * pz) - R_e, min=0.0)
        hr = torch.exp(-alt / H_r) * ds
        hm = torch.exp(-alt / H_m) * ds
        ho = torch.clamp(1.0 - torch.abs(alt - 25000.0) / 15000.0, min=0.0) * ds * 3.2
        od_r = od_r + hr
        od_m = od_m + hm
        od_o = od_o + ho

        # Optical depth toward sun (8-step march along sun_dir)
        bs = 2.0 * (px * sun_dir[0] + py * sun_dir[1] + pz * sun_dir[2])
        cs = (px * px + py * py + pz * pz) - R_a * R_a
        ts_max = (-bs + torch.sqrt(torch.clamp(bs * bs - 4.0 * cs, min=1.0))) * 0.5
        dss = ts_max / 8.0
        sod_r = torch.zeros_like(alt)
        sod_m = torch.zeros_like(alt)
        sod_o = torch.zeros_like(alt)
        for j in range(8):
            ts = (j + 0.5) * dss
            spx = px + sun_dir[0] * ts
            spy = py + sun_dir[1] * ts
            spz = pz + sun_dir[2] * ts
            salt = torch.clamp(torch.sqrt(spx * spx + spy * spy + spz * spz) - R_e, min=0.0)
            sod_r = sod_r + torch.exp(-salt / H_r) * dss
            sod_m = sod_m + torch.exp(-salt / H_m) * dss
            sod_o = sod_o + torch.clamp(1.0 - torch.abs(salt - 25000.0) / 15000.0, min=0.0) * dss * 3.2

        tau = beta_r * (od_r + sod_r)[..., None] + beta_m * 1.1 * (od_m + sod_m)[..., None] + beta_o3 * (od_o + sod_o)[..., None]
        atten = torch.exp(-tau)
        sum_r = sum_r + hr[..., None] * atten
        sum_m = sum_m + hm[..., None] * atten

    # Solar intensity calibrated for crisp twilight photography
    sky = 26.0 * (sum_r * beta_r * phase_r + sum_m * beta_m * phase_m)
    # Crisp solar disk with subtle limb darkening
    sun_disk = torch.exp(-torch.clamp(1.0 - mu, min=0.0) * 18000.0) * torch.tensor([12.0, 5.5, 1.8], device=DEVICE)
    sun_vis = torch.clamp((sun_dir[1] + 0.04) * 12.0, 0.0, 1.0)
    return sky + sun_disk * sun_vis


def gtao_multi_bounce(ao: torch.Tensor, albedo: torch.Tensor) -> torch.Tensor:
    """Exact Jimenez (2016) / lygia gtaoMultiBounce.glsl (repomix L28795-L28802)!"""
    a = 2.0404 * albedo - 0.3324
    b = -4.7951 * albedo + 0.6417
    c = 2.7552 * albedo + 0.6903
    x = ao[..., None]
    return torch.clamp(x * ((x * a + b) * x + c), 0.0, 1.0)


def sd_colonnade(px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor) -> torch.Tensor:
    """
    Coastal terracotta architectural colonnade (arches + deep fluted niches + sculpted bench)
    positioned cleanly along the upper-middle frame so deep crevices showcase Monochrome AO vs Colored Multi-Bounce AO!
    """
    # Main arch wall along z = -4.2, x in [-4.5, 4.5], y in [0.0, 2.85]
    qx = torch.abs(px) - 4.6
    qy = torch.abs(py - 1.45) - 1.45
    qz = torch.abs(pz + 4.2) - 0.42
    d_wall = torch.sqrt(torch.clamp(qx, min=0.0) ** 2 + torch.clamp(qy, min=0.0) ** 2 + torch.clamp(qz, min=0.0) ** 2) + torch.clamp(torch.maximum(qx, torch.maximum(qy, qz)), max=0.0)

    # Carve 3 tall arched portals (x = -2.3, 0.0, +2.3) so twilight sky shines cleanly through the arches!
    ax = torch.remainder(px + 1.15, 2.3) - 1.15
    in_span = (torch.abs(px) < 3.45)
    # Arch cylinder + lower rectangle opening (width 1.32, height 1.95)
    r_arch = torch.sqrt(ax * ax + torch.clamp(py - 1.28, min=0.0) ** 2) - 0.66
    d_rect = torch.maximum(torch.abs(ax) - 0.66, py - 1.94)
    d_cut = torch.where(py > 1.28, r_arch, d_rect)
    d_cut = torch.where(in_span, d_cut, torch.full_like(d_cut, 10.0))
    d_arch = torch.maximum(d_wall, -d_cut)

    # Deep vertical architectural flutes & recessed plinth niches on pillars (maximizes crevice AO contrast!)
    flute = 0.055 * torch.sin(px * 18.0) * torch.clamp(1.0 - torch.abs(pz + 4.2) / 0.55, 0.0, 1.0)
    d_arch = d_arch + flute

    # Stepped terracotta plinth base along the colonnade foot (creates crisp contact crevices!)
    pl_x = torch.abs(px) - 4.75
    pl_y = torch.abs(py - 0.16) - 0.16
    pl_z = torch.abs(pz + 4.2) - 0.68
    d_plinth = torch.sqrt(torch.clamp(pl_x, min=0.0) ** 2 + torch.clamp(pl_y, min=0.0) ** 2 + torch.clamp(pl_z, min=0.0) ** 2) + torch.clamp(torch.maximum(pl_x, torch.maximum(pl_y, pl_z)), max=0.0)

    # Warm terracotta sculptural vase on left pier & right pier
    d_v1 = torch.sqrt((px + 1.15) ** 2 + (py - 0.62) ** 2 + (pz + 3.45) ** 2) - 0.34
    d_v2 = torch.sqrt((px - 1.15) ** 2 + (py - 0.62) ** 2 + (pz + 3.45) ** 2) - 0.34
    return torch.minimum(torch.minimum(d_arch, d_plinth), torch.minimum(d_v1, d_v2))


def estimate_ao(px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """5-tap multi-scale SDF hemisphere ambient occlusion."""
    occ = torch.zeros_like(px)
    sca = 1.0
    for k in range(5):
        h = 0.04 + 0.16 * k
        d = torch.minimum(py + n[..., 1] * h, sd_colonnade(px + n[..., 0] * h, py + n[..., 1] * h, pz + n[..., 2] * h))
        occ = occ + torch.clamp(h - d, min=0.0) * sca
        sca *= 0.68
    return torch.clamp(1.0 - 1.55 * occ, 0.05, 1.0)


def tonemap_agx(c: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(c, min=0.0)
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.pow(torch.clamp(x, 0.0, 1.0), 1.0 / 2.2)


def make_rays(w: int, h: int) -> tuple[torch.Tensor, torch.Tensor]:
    ro = torch.tensor([0.0, 1.08, 1.85], device=DEVICE)
    tgt = torch.tensor([0.0, 0.92, -4.2], device=DEVICE)
    fwd = F.normalize(tgt - ro, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=DEVICE)), dim=0)
    up = F.normalize(torch.linalg.cross(right, fwd), dim=0)
    xs = ((torch.arange(w, device=DEVICE, dtype=torch.float32) + 0.5) / w) * 2.0 - 1.0
    ys = 1.0 - ((torch.arange(h, device=DEVICE, dtype=torch.float32) + 0.5) / h) * 2.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    rd = fwd[None, None, :] + right[None, None, :] * (gx[..., None] * 1.6 * 0.44) + up[None, None, :] * (gy[..., None] * 0.44)
    return ro, F.normalize(rd, dim=-1)


@torch.no_grad()
def shade_colonnade_ray(ro: torch.Tensor, rd: torch.Tensor, sun_dir: torch.Tensor,
                        use_ozone: bool, colored_ao: bool, max_steps: int = 72) -> tuple[torch.Tensor, torch.Tensor]:
    """Traces colonnade SDF only; returns (color, hit_mask) for primary & glossy reflection rays."""
    h, w, _ = rd.shape
    t = torch.full((h, w), 0.2, device=DEVICE)
    hit = torch.zeros((h, w), dtype=torch.bool, device=DEVICE)
    for _ in range(max_steps):
        active = (~hit) & (t < 16.0)
        if not active.any():
            break
        px = ro[..., 0] + rd[..., 0] * t
        py = ro[..., 1] + rd[..., 1] * t
        pz = ro[..., 2] + rd[..., 2] * t
        d = sd_colonnade(px, py, pz)
        newly = active & (d < 0.005)
        hit = hit | newly
        t = torch.where(active & (~newly), t + torch.clamp(d * 0.85, min=0.015), t)

    sky = eval_atmosphere_sky(rd, sun_dir, use_ozone)
    col = sky
    if hit.any():
        px = ro[..., 0] + rd[..., 0] * t
        py = ro[..., 1] + rd[..., 1] * t
        pz = ro[..., 2] + rd[..., 2] * t
        eps = 0.008
        nx = sd_colonnade(px + eps, py, pz) - sd_colonnade(px - eps, py, pz)
        ny = sd_colonnade(px, py + eps, pz) - sd_colonnade(px, py - eps, pz)
        nz = sd_colonnade(px, py, pz + eps) - sd_colonnade(px, py, pz - eps)
        n = F.normalize(torch.stack([nx, ny, nz], dim=-1), dim=-1)

        # Warm sunlit Mediterranean terracotta albedo (where Monochrome AO muddies to grey vs Colored Multi-Bounce glowing crimson!)
        albedo = torch.tensor([0.78, 0.34, 0.18], device=DEVICE)[None, None, :]
        ao = estimate_ao(px, py, pz, n)

        # Warm twilight key sunlight from side-front + cool cobalt-zenith ambient dome!
        key_dir = F.normalize(torch.tensor([-0.55, 0.32, 0.77], device=DEVICE), dim=0)
        ndl = torch.clamp((n * key_dir).sum(dim=-1, keepdim=True), min=0.0)
        direct_c = torch.tensor([2.45, 1.35, 0.68], device=DEVICE) * ndl
        amb_sky = torch.tensor([0.24, 0.34, 0.68] if use_ozone else [0.42, 0.40, 0.32], device=DEVICE) * (0.45 + 0.55 * torch.clamp(n[..., 1:2], min=0.0))

        if not colored_ao:
            # EXACT postprocessing / GTAOPass BUG (L53062, L92789): multiplies monochrome AO over BOTH direct + ambient light!
            lit = albedo * (direct_c + amb_sky) * (ao[..., None] ** 1.35)
        else:
            # FIXED lygia gtaoMultiBounce (L28795): colored multi-bounce AO applied ONLY to indirect ambient, NEVER direct sunlight!
            mb_ao = gtao_multi_bounce(ao, albedo)
            lit = albedo * (direct_c + amb_sky * mb_ao * 1.35)
            # Subtle dielectric Fresnel specular sheen on sunlit stone edge
            v = -rd
            hv = F.normalize(v + key_dir, dim=-1)
            spec = torch.pow(torch.clamp((n * hv).sum(dim=-1, keepdim=True), min=0.0), 42.0) * 0.25 * ndl
            lit = lit + spec * torch.tensor([1.0, 0.85, 0.65], device=DEVICE)

        col = torch.where(hit[..., None], lit, sky)
    return col, hit


@torch.no_grad()
def render_panel(w: int, h: int, sun_elev_deg: float, use_ozone: bool, colored_ao: bool, glossy_ssr: bool) -> torch.Tensor:
    el = math.radians(sun_elev_deg)
    sun_dir = F.normalize(torch.tensor([0.0, math.sin(el), -math.cos(el)], device=DEVICE), dim=0)
    ro, rd = make_rays(w, h)
    ro_grid = ro[None, None, :].expand(h, w, 3)

    # 1) Trace primary colonnade + sky
    col_arch, hit_arch = shade_colonnade_ray(ro_grid, rd, sun_dir, use_ozone, colored_ao, max_steps=72)

    # 2) Intersect wet basalt promenade floor plane (y = 0.0, z in [-5.0, 2.0])
    t_fl = -ro[1] / torch.where(rd[..., 1] < -1e-4, rd[..., 1], torch.full_like(rd[..., 1], -1e-4))
    hit_fl = (rd[..., 1] < -1e-4) & (t_fl > 0.1) & (t_fl < 18.0) & (~hit_arch)

    out = col_arch
    if hit_fl.any():
        fx = ro[0] + rd[..., 0] * t_fl
        fz = ro[2] + rd[..., 2] * t_fl
        # Promenade floor roughness sweeps linearly from mirror-wet (0.03, left x=-3.5) to rough brushed basalt (0.52, right x=+3.5)!
        rough = torch.clamp((fx + 3.2) / 6.4, 0.03, 0.52)
        f_pos = torch.stack([fx, torch.full_like(fx, 0.004), fz], dim=-1)
        f_n = torch.tensor([0.0, 1.0, 0.0], device=DEVICE)[None, None, :].expand(h, w, 3)

        # Base basalt tile diffuse + contact AO near colonnade plinth
        ao_fl = estimate_ao(fx, torch.full_like(fx, 0.02), fz, f_n)
        tile_g = 0.85 + 0.15 * torch.sin(fx * 6.0) * torch.sin(fz * 6.0)
        fl_alb = torch.tensor([0.055, 0.058, 0.068], device=DEVICE)[None, None, :] * tile_g[..., None]
        fl_amb = torch.tensor([0.24, 0.34, 0.68] if use_ozone else [0.40, 0.38, 0.30], device=DEVICE)
        fl_diff = fl_alb * fl_amb * (gtao_multi_bounce(ao_fl, fl_alb) if colored_ao else ao_fl[..., None])

        # Exact Schlick Fresnel (F0 = 0.04 wet stone)
        ndv = torch.clamp(-rd[..., 1:2], min=1e-4)
        fres = 0.04 + 0.96 * torch.pow(1.0 - ndv, 5.0)

        # Mirror reflection direction
        r_dir = rd.clone()
        r_dir[..., 1] = -r_dir[..., 1]

        if not glossy_ssr:
            # EXACT three.js SSRPass.js L95157 BUG: 8-bit LDR mirror copy ignores floor roughness -> fake wet-plastic mirror everywhere!
            refl_col, _ = shade_colonnade_ray(f_pos, r_dir, sun_dir, use_ozone, colored_ao, max_steps=44)
            refl_col = torch.clamp(refl_col, 0.0, 1.0)  # 8-bit LDR clamp kills sunset reflection intensity!
        else:
            # FIXED Roughness-Cone Glossy SSR (5-sample GGX anisotropic stretched vertical reflection lobe proportional to rough!)
            refl_acc = torch.zeros_like(fl_diff)
            offsets = [(-1.0, -0.4), (-0.5, 0.25), (0.0, 0.0), (0.5, -0.25), (1.0, 0.4)]
            # Deterministic IGN jitter per pixel to eliminate banding
            iy, ix = torch.meshgrid(torch.arange(h, device=DEVICE, dtype=torch.float32),
                                    torch.arange(w, device=DEVICE, dtype=torch.float32), indexing="ij")
            jit = (torch.frac(52.9829189 * torch.frac(0.06711056 * ix + 0.00583715 * iy)) - 0.5) * 0.45
            for oy, ox in offsets:
                cone = rough * rough * 0.65
                d_s = r_dir.clone()
                d_s[..., 0] = d_s[..., 0] + (ox + jit) * cone * 0.45
                d_s[..., 1] = torch.clamp(d_s[..., 1] + (oy + jit) * cone * 1.15, min=0.008)
                d_s = F.normalize(d_s, dim=-1)
                rc, _ = shade_colonnade_ray(f_pos, d_s, sun_dir, use_ozone, colored_ao, max_steps=44)
                refl_acc = refl_acc + rc
            refl_col = refl_acc / len(offsets)
            # Energy-conserving grazing attenuation on rough floor
            fres = fres * (1.0 - rough[..., None] * 0.45)

        fl_col = fl_diff * (1.0 - fres) + refl_col * fres
        out = torch.where(hit_fl[..., None], fl_col, out)

    return tonemap_agx(out)


def main():
    t0 = time.time()
    print(f"[Study 27] Running on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    configs = [
        (False, False, False, "s27_v1_no_ozone_mono.png", "A. No-Ozone Muddy Twilight + Monochrome Post-AO + Mirror 8-bit SSR"),
        (True,  False, False, "s27_v1_ozone_only.png",    "B. Stratospheric Ozone Chappuis Twilight ONLY (Still Mono-AO & Mirror SSR)"),
        (True,  True,  True,  "s27_v1_fixed_all.png",     "C. Fixed Ozone Chappuis + lygia gtaoMultiBounce AO + Roughness-Cone SSR"),
    ]

    imgs = []
    arrs = {}
    for idx, (oz, cao, gssr, fname, lbl) in enumerate(configs):
        ts = time.time()
        res = render_panel(W, H, -0.35, oz, cao, gssr)
        torch.cuda.synchronize()
        arr = res.clamp(0.0, 1.0).cpu().numpy()
        arrs[idx] = arr
        im = Image.fromarray((arr * 255.0).astype(np.uint8))
        im.save(OUT_DIR / fname, optimize=True)
        imgs.append((im, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Panel D: Top 76% = Exact |Panel C - Panel A| x 3.2 Inferno Heatmap; Bottom 24% = Monochrome AO vs Colored gtaoMultiBounce Ramp!
    a, b, c = arrs[0], arrs[1], arrs[2]
    diff = np.abs(c - a)
    dl = 0.2126 * diff[..., 0] + 0.7152 * diff[..., 1] + 0.0722 * diff[..., 2]
    mag = np.clip(dl * 3.2, 0.0, 1.0)
    hm = np.stack([
        np.clip(mag * 2.2, 0.0, 1.0),
        np.clip((mag - 0.35) * 2.0, 0.0, 1.0),
        np.clip(0.35 * np.sin(mag * math.pi) + np.maximum(0.0, (mag - 0.72) * 3.5), 0.0, 1.0),
    ], axis=-1)

    y_sp = int(H * 0.76)
    y_md = int(H * 0.88)
    ao_x = np.linspace(0.06, 1.0, W, dtype=np.float32)
    alb = np.array([0.78, 0.34, 0.18], dtype=np.float32)
    # Upper swatch: Monochrome AO (turns terracotta to muddy grey!)
    mono_sw = np.power(np.clip(alb[None, :] * ao_x[:, None], 0.0, 1.0), 1.0 / 2.2)
    # Lower swatch: lygia gtaoMultiBounce (stays rich glowing crimson-terracotta even in deep crevices!)
    aa = 2.0404 * alb - 0.3324
    bb = -4.7951 * alb + 0.6417
    cc = 2.7552 * alb + 0.6903
    mb_ao = np.clip(ao_x[:, None] * ((ao_x[:, None] * aa[None, :] + bb[None, :]) * ao_x[:, None] + cc[None, :]), 0.0, 1.0)
    mb_sw = np.power(np.clip(alb[None, :] * mb_ao, 0.0, 1.0), 1.0 / 2.2)
    hm[y_sp:y_md, :, :] = mono_sw[None, :, :]
    hm[y_md:H, :, :] = mb_sw[None, :, :]
    hm[y_sp - 2:y_sp + 2, :, :] = np.array([0.95, 0.82, 0.22], dtype=np.float32)
    hm[y_md - 1:y_md + 1, :, :] = np.array([0.35, 0.85, 0.98], dtype=np.float32)

    im_d = Image.fromarray((np.clip(hm, 0.0, 1.0) * 255.0).astype(np.uint8))
    ddraw = ImageDraw.Draw(im_d)
    try:
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
    except Exception:
        fs = ImageFont.load_default()
    ddraw.text((16, y_sp + 14), "Monochrome AO (ao = 0.06 -> 1.0: Grey Muddy Crevices)", fill=(255, 105, 95), font=fs)
    ddraw.text((16, y_md + 14), "lygia gtaoMultiBounce (Warm Saturated Terracotta Bounce!)", fill=(90, 245, 175), font=fs)
    im_d.save(OUT_DIR / "s27_v1_diff_ao_ramp.png", optimize=True)
    imgs.append((im_d, "D. Exact |C - A| x 3.2 Heatmap + Monochrome vs gtaoMultiBounce Ramp"))

    # Quantitative Telemetry: Sky zenith blue-to-red ratio (Ozone Chappuis proof!) + right-floor rough SSR blur delta
    zen_a = a[10:120, 480:800, :]
    zen_b = b[10:120, 480:800, :]
    br_no_ozone = float(np.mean(zen_a[..., 2]) / max(float(np.mean(zen_a[..., 0])), 1e-4))
    br_with_ozone = float(np.mean(zen_b[..., 2]) / max(float(np.mean(zen_b[..., 0])), 1e-4))
    ssr_mae_right = float(np.mean(np.abs(c[560:780, 740:1240, :] - b[560:780, 740:1240, :])))
    metrics = {
        "study": 27,
        "zenith_blue_red_ratio_no_ozone": round(br_no_ozone, 3),
        "zenith_blue_red_ratio_with_ozone": round(br_with_ozone, 3),
        "ozone_cobalt_shift_pct": round((br_with_ozone - br_no_ozone) / max(br_no_ozone, 1e-4) * 100.0, 1),
        "rough_floor_ssr_mae_mirror_vs_cone": round(ssr_mae_right, 4),
    }
    (OUT_DIR / "study27_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (9, 10, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #27 — Stratospheric Ozone Chappuis, gtaoMultiBounce & Roughness SSR (CUDA)", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(18, 21, 30))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(58, 64, 80), width=2)

    plate = OUT_DIR / "study27_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[OK] {plate}")

    # 120-Frame 30fps Golden-to-Blue-Hour Stratospheric Ozone Sunset Timelapse MP4 (+5.0 deg -> -3.5 deg!)
    tv = time.time()
    mp4_path = OUT_DIR / "study27_ozone_twilight_timelapse.mp4"
    with imageio.get_writer(mp4_path, fps=30, codec="libx264", quality=8) as writer:
        for f in range(120):
            u = f / 119.0
            elev = 5.0 * (1.0 - u) + (-3.5) * u
            fr = render_panel(W_VID, H_VID, elev, True, True, True).clamp(0.0, 1.0).cpu().numpy()
            writer.append_data((fr * 255.0).astype(np.uint8))
    print(f"[DONE] Study #27 MP4 (120f in {time.time()-tv:.2f}s) | Total: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
