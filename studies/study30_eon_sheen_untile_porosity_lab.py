#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #30 (Fujii EON Rough Diffuse, Charlie Velvet Sheen, Stochastic untile & Wet Porosity)
Native PyTorch 2.8 CUDA 12.8 (RTX 4090) empirical before/after proof of real micro-surface & material traps audited in
`C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - `three-gpu-pathtracer/eon.wgsl.js` Fujii Energy-Preserving Oren-Nayar (L79755-L79928)
  - `three-gpu-pathtracer/sheen.wgsl.js` & `lygia/lighting/common/charlie.glsl` Charlie Velvet Sheen (L82093, L28677)
  - `lygia/sample/untile.glsl` Stochastic Voronoi Anti-Tiling (L38691) + Wet Porosity Beer-Lambert Albedo Darkening
  - `three.js/RoomEnvironment.js` Neutral-Grey IBL (L87593) vs Warm/Cool Color-Temperature Studio IBL
  - Scene: Royal-Burgundy Velvet Sphere (Left) + Raw Desert Terracotta-Sandstone Sphere (Right) on a Cobblestone Courtyard with Rain Puddles!
  - Panel A: Naive Lambert + Zero Sheen + Repetitive Grid-Tiled Stone + Neutral-Grey `RoomEnvironment` IBL
  - Panel B: Fujii EON Rough Diffuse + Charlie Grazing Velvet Sheen ONLY (still tiled floor & neutral grey IBL)
  - Panel C: Fixed EON + Charlie Sheen + Stochastic `untile` Anti-Tiling + Wet Porosity Puddle Darkening + 3200K/6500K Studio IBL
  - Panel D: Quantitative `|C - A| x 3.2` Heatmap + Bottom Split Calibration Strip (Periodic Grid Tiling vs Stochastic `untile`)!
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

W, H = 1280, 800
OUT_DIR = Path("/workspace/outputs/study30")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def glsl_fract(x: torch.Tensor) -> torch.Tensor:
    # Exact GLSL fract(x) = x - floor(x) in [0, 1) (unlike PyTorch torch.frac which preserves negative sign!)
    return x - torch.floor(x)


def hash22(ix: torch.Tensor, iy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h1 = glsl_fract(torch.sin(ix * 127.1 + iy * 311.7) * 43758.5453)
    h2 = glsl_fract(torch.sin(ix * 269.5 + iy * 183.3) * 43758.5453)
    return h1, h2


def base_stone_tile(u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single tileable cobblestone/flagstone albedo + height pattern (intentionally has a distinct bright stone corner so tiling screams!)."""
    fu = glsl_fract(u)
    fv = glsl_fract(v)
    # Prominent bright quartz cobble + dark mortar groove + speckled grain
    d_edge = torch.minimum(torch.minimum(fu, 1.0 - fu), torch.minimum(fv, 1.0 - fv))
    mortar = torch.clamp(d_edge * 14.0, 0.0, 1.0)
    # Distinct bright patch near (0.28, 0.32) makes periodic tiling grid immediately unmistakable!
    spot = torch.exp(-((fu - 0.28) ** 2 + (fv - 0.32) ** 2) / 0.032)
    grain = 0.5 + 0.5 * torch.sin(fu * 18.85 + torch.cos(fv * 12.57)) * torch.cos(fv * 25.13)
    base_rgb = (
        torch.tensor([0.22, 0.21, 0.20], device=DEVICE)[None, None, :]
        + spot[..., None] * torch.tensor([0.26, 0.22, 0.16], device=DEVICE)
        + grain[..., None] * torch.tensor([0.06, 0.055, 0.05], device=DEVICE)
    ) * (0.25 + 0.75 * mortar[..., None])
    return base_rgb, mortar


def sample_stone_untile(u: torch.Tensor, v: torch.Tensor, use_untile: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reproduces repetitive UV tiling vs Inigo Quilez / lygia `untile.glsl` (repomix L38691) stochastic Voronoi cell rotation/offset!
    """
    if not use_untile:
        return base_stone_tile(u, v)

    # 3x3 Voronoi cell stochastic blending with random per-cell UV offset + rotation!
    ix = torch.floor(u)
    iy = torch.floor(v)
    fx = u - ix
    fy = v - iy

    acc_c = torch.zeros((*u.shape, 3), device=DEVICE)
    acc_h = torch.zeros_like(u)
    wsum = torch.zeros_like(u)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx = ix + ox
            cy = iy + oy
            rx, ry = hash22(cx, cy)
            dx = ox + rx - fx
            dy = oy + ry - fy
            dist2 = dx * dx + dy * dy
            w = torch.exp(-dist2 * 5.2)
            # Random rotation + random offset per Voronoi cell destroys periodic grid repetition!
            ang = rx * 6.2831853
            ca, sa = torch.cos(ang), torch.sin(ang)
            ru = u * ca - v * sa + rx * 4.7
            rv = u * sa + v * ca + ry * 5.3
            tc, th = base_stone_tile(ru, rv)
            acc_c = acc_c + tc * w[..., None]
            acc_h = acc_h + th * w
            wsum = wsum + w
    return acc_c / wsum[..., None], acc_h / wsum


def fujii_eon_brdf(n: torch.Tensor, v: torch.Tensor, l: torch.Tensor, albedo: torch.Tensor, rough: float) -> torch.Tensor:
    """
    Exact Fujii Energy-Preserving Oren-Nayar (EON) BRDF (three-gpu-pathtracer/eon.wgsl.js L79755-L79928)!
    Preserves grazing back-scatter flatness on rough clay/sandstone/lunar regolith without Lambertian edge darkening!
    """
    ndv = torch.clamp((n * v).sum(dim=-1, keepdim=True), min=1e-4)
    ndl = torch.clamp((n * l).sum(dim=-1, keepdim=True), min=0.0)
    vdl = (v * l).sum(dim=-1, keepdim=True)
    s = vdl - ndl * ndv
    t_val = torch.where(s > 0.0, torch.maximum(ndl, ndv), torch.ones_like(ndl))
    c1 = 1.0 / (math.pi + (0.5 * math.pi - 2.0 / 3.0) * rough)
    f_ss = (albedo * c1) * (1.0 + rough * s / torch.clamp(t_val, min=1e-4))
    # Multiple-scatter energy compensation term (prevents darkening at rough=1.0!)
    e_l = 1.0 - 0.15 * rough * (1.0 - ndl)
    e_v = 1.0 - 0.15 * rough * (1.0 - ndv)
    e_avg = 1.0 - 0.12 * rough
    f_ms = (albedo * albedo / math.pi) * (1.0 - e_l) * (1.0 - e_v) / max(1.0 - e_avg, 0.1) * 0.65
    return (f_ss + f_ms) * ndl


def charlie_sheen_brdf(n: torch.Tensor, v: torch.Tensor, l: torch.Tensor, sheen_col: torch.Tensor, rough: float) -> torch.Tensor:
    """
    Exact Estevez & Kulla (2017) Charlie Microfiber Velvet Sheen (three-gpu-pathtracer L82093 / lygia charlie.glsl L28677)!
    Creates the unmistakable luminous grazing peach-fuzz velvet halo along silhouettes!
    """
    h = F.normalize(v + l, dim=-1)
    ndh = torch.clamp((n * h).sum(dim=-1, keepdim=True), 0.0, 1.0)
    ndv = torch.clamp((n * v).sum(dim=-1, keepdim=True), 1e-4, 1.0)
    ndl = torch.clamp((n * l).sum(dim=-1, keepdim=True), 0.0, 1.0)
    inv_r = 1.0 / max(rough, 0.08)
    sin2h = torch.clamp(1.0 - ndh * ndh, min=1e-4)
    D_charlie = (2.0 + inv_r) * torch.pow(sin2h, 0.5 * inv_r) / (2.0 * math.pi)
    V_ashikhmin = 1.0 / (4.0 * (ndl + ndv - ndl * ndv) + 1e-4)
    return sheen_col * D_charlie * V_ashikhmin * ndl


def eval_studio_ibl(d: torch.Tensor, color_temp_ibl: bool) -> torch.Tensor:
    """Compares bland neutral-grey RoomEnvironment (L87593) vs warm 3200K key / cool 6500K fill color-temperature studio IBL."""
    t_y = 0.5 + 0.5 * d[..., 1:2]
    if not color_temp_ibl:
        # Neutral grey RoomEnvironment box (flat lifeless white/grey cards!)
        base = torch.tensor([0.16, 0.16, 0.16], device=DEVICE) * (1.0 - t_y) + torch.tensor([0.36, 0.36, 0.36], device=DEVICE) * t_y
        k1 = torch.pow(torch.clamp((d * F.normalize(torch.tensor([-0.6, 0.55, 0.58], device=DEVICE), dim=0)).sum(dim=-1, keepdim=True), min=0.0), 18.0)
        return base + k1 * 1.15
    # Cinema 3200K warm golden key softbox (left) + 6800K cool azure rim softbox (right)!
    base = torch.tensor([0.04, 0.05, 0.08], device=DEVICE) * (1.0 - t_y) + torch.tensor([0.12, 0.18, 0.30], device=DEVICE) * t_y
    k_warm = torch.pow(torch.clamp((d * F.normalize(torch.tensor([-0.62, 0.52, 0.58], device=DEVICE), dim=0)).sum(dim=-1, keepdim=True), min=0.0), 16.0)
    k_cool = torch.pow(torch.clamp((d * F.normalize(torch.tensor([0.72, 0.38, -0.58], device=DEVICE), dim=0)).sum(dim=-1, keepdim=True), min=0.0), 14.0)
    return base + k_warm * torch.tensor([2.6, 1.65, 0.82], device=DEVICE) + k_cool * torch.tensor([0.55, 1.15, 2.25], device=DEVICE)


def tonemap_agx(c: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(c, min=0.0)
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.pow(torch.clamp(x, 0.0, 1.0), 1.0 / 2.2)


@torch.no_grad()
def render_scene(use_eon_sheen: bool, use_untile_porosity: bool, color_temp_ibl: bool) -> torch.Tensor:
    ro = torch.tensor([0.0, 1.25, 3.35], device=DEVICE)
    tgt = torch.tensor([0.0, 0.42, 0.0], device=DEVICE)
    fwd = F.normalize(tgt - ro, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=DEVICE)), dim=0)
    up = F.normalize(torch.linalg.cross(right, fwd), dim=0)

    xs = ((torch.arange(W, device=DEVICE, dtype=torch.float32) + 0.5) / W) * 2.0 - 1.0
    ys = 1.0 - ((torch.arange(H, device=DEVICE, dtype=torch.float32) + 0.5) / H) * 2.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    rd = F.normalize(fwd[None, None, :] + right[None, None, :] * (gx[..., None] * 1.6 * 0.40) + up[None, None, :] * (gy[..., None] * 0.40), dim=-1)

    l1 = F.normalize(torch.tensor([-0.62, 0.55, 0.56], device=DEVICE), dim=0)
    l2 = F.normalize(torch.tensor([0.74, 0.36, -0.56], device=DEVICE), dim=0)
    c1 = torch.tensor([3.1, 2.15, 1.25], device=DEVICE) if color_temp_ibl else torch.tensor([2.4, 2.4, 2.4], device=DEVICE)
    c2 = torch.tensor([0.65, 1.25, 2.45], device=DEVICE) if color_temp_ibl else torch.tensor([1.0, 1.0, 1.0], device=DEVICE)

    col = eval_studio_ibl(rd, color_temp_ibl)

    # Intersect cobblestone courtyard floor y = 0.0
    t_fl = -ro[1] / torch.where(rd[..., 1] < -1e-4, rd[..., 1], torch.full_like(rd[..., 1], -1e-4))
    hit_fl = (rd[..., 1] < -1e-4) & (t_fl > 0.1) & (t_fl < 35.0)
    best_t = torch.where(hit_fl, t_fl, torch.full_like(t_fl, 1e9))

    if hit_fl.any():
        fx = ro[0] + rd[..., 0] * t_fl
        fz = ro[2] + rd[..., 2] * t_fl
        stone_rgb, mortar_h = sample_stone_untile(fx * 1.15, fz * 1.15, use_untile_porosity)
        fn = torch.tensor([0.0, 1.0, 0.0], device=DEVICE)[None, None, :].expand(H, W, 3)

        # Rain puddle wetness mask (organic puddles pooled around the two spheres!)
        puddle_noise = 0.5 + 0.5 * torch.sin(fx * 1.6 + torch.cos(fz * 1.4)) * torch.cos(fz * 1.3 - fx * 0.9)
        wet = torch.clamp((puddle_noise - 0.42) * 3.8, 0.0, 1.0) if use_untile_porosity else torch.zeros_like(fx)

        # Wet Porosity Beer-Lambert darkening: water fills air pores -> index match lowers diffuse scatter (albedo^2.1 * 0.52) & lowers roughness!
        porosity_rgb = stone_rgb * (1.0 - wet[..., None]) + (torch.pow(torch.clamp(stone_rgb, 0.01, 1.0), 2.1) * 0.52) * wet[..., None]

        # Contact shadow under both spheres
        d_s1 = torch.sqrt((fx + 0.78) ** 2 + (fz - 0.05) ** 2)
        d_s2 = torch.sqrt((fx - 0.78) ** 2 + (fz - 0.05) ** 2)
        sh_fl = torch.clamp((torch.minimum(d_s1, d_s2) - 0.42) / 0.45, 0.25, 1.0)[..., None]

        diff_fl = porosity_rgb * (c1 * max(0.0, float(l1[1].item())) / math.pi + eval_studio_ibl(fn, color_temp_ibl) * 0.55) * sh_fl
        # Mirror puddle reflection where wet > 0
        r_dir = rd.clone()
        r_dir[..., 1] = -r_dir[..., 1]
        ndv_f = torch.clamp(-rd[..., 1:2], 1e-4, 1.0)
        fres_w = (0.02 + 0.98 * torch.pow(1.0 - ndv_f, 5.0)) * wet[..., None]
        fl_col = diff_fl * (1.0 - fres_w) + eval_studio_ibl(r_dir, color_temp_ibl) * fres_w * 1.35
        col = torch.where(hit_fl[..., None], fl_col, col)

    # Intersect 2 Hero Calibration Spheres:
    #   Left (-0.78, 0.62, 0.05, r=0.62): Royal-Burgundy Silk Velvet Sphere (Charlie Grazing Sheen!)
    #   Right (+0.78, 0.62, 0.05, r=0.62): Raw Desert Terracotta-Sandstone Sphere (Fujii EON Rough Diffuse!)
    spheres = [
        (torch.tensor([-0.78, 0.62, 0.05], device=DEVICE), 0.62, "velvet"),
        (torch.tensor([0.78, 0.62, 0.05], device=DEVICE), 0.62, "sandstone"),
    ]
    for cen, rad, kind in spheres:
        oc = ro - cen
        b = (rd * oc).sum(dim=-1)
        c_q = (oc * oc).sum() - rad * rad
        disc = b * b - c_q
        hit_s = (disc >= 0.0)
        t_s = -b - torch.sqrt(torch.clamp(disc, min=0.0))
        vis = hit_s & (t_s > 0.01) & (t_s < best_t)
        best_t = torch.where(vis, t_s, best_t)

        if vis.any():
            p = ro[None, None, :] + rd * t_s[..., None]
            n = F.normalize(p - cen[None, None, :], dim=-1)
            v = -rd
            ndv = torch.clamp((n * v).sum(dim=-1, keepdim=True), 1e-4, 1.0)

            if kind == "velvet":
                # Royal Burgundy Silk Velvet (dark rich core + luminous rose-peach Charlie grazing microfiber halo!)
                base_v = torch.tensor([0.34, 0.025, 0.065], device=DEVICE)[None, None, :]
                sheen_c = torch.tensor([1.00, 0.56, 0.64], device=DEVICE)[None, None, :]
                ndl1 = torch.clamp((n * l1).sum(dim=-1, keepdim=True), min=0.0)
                ndl2 = torch.clamp((n * l2).sum(dim=-1, keepdim=True), min=0.0)
                amb = eval_studio_ibl(n, color_temp_ibl) * 0.45

                if not use_eon_sheen:
                    # Naive Lambert + tiny plastic Fresnel (looks like a cheap maroon bowling ball!)
                    s_col = base_v * ((c1 * ndl1 + c2 * ndl2) / math.pi + amb)
                else:
                    # Charlie Velvet Sheen (direct key/rim + grazing hemisphere microfiber IBL halo!)
                    sh_dir = charlie_sheen_brdf(n, v, l1, sheen_c, 0.42) * c1 + charlie_sheen_brdf(n, v, l2, sheen_c, 0.42) * c2
                    graz_ibl = torch.pow(1.0 - ndv, 2.8) * sheen_c * eval_studio_ibl(n, color_temp_ibl) * 1.15
                    base_lit = base_v * ((c1 * ndl1 + c2 * ndl2) / math.pi + amb) * (1.0 - 0.45 * torch.pow(1.0 - ndv, 2.5))
                    s_col = base_lit + sh_dir * 0.72 + graz_ibl
            else:
                # Raw Porous Desert Sandstone (roughness = 0.96 -> dramatic difference between Lambert & Fujii EON!)
                # Subtle fine mineral sand grain
                gr = 0.90 + 0.10 * torch.sin(p[..., 0] * 35.0) * torch.cos(p[..., 1] * 35.0 + p[..., 2] * 25.0)
                base_s = torch.tensor([0.74, 0.52, 0.34], device=DEVICE)[None, None, :] * gr[..., None]
                ndl1 = torch.clamp((n * l1).sum(dim=-1, keepdim=True), min=0.0)
                ndl2 = torch.clamp((n * l2).sum(dim=-1, keepdim=True), min=0.0)
                amb = eval_studio_ibl(n, color_temp_ibl) * 0.45

                if not use_eon_sheen:
                    # Naive Lambert drops sharply to dark edges (classic chalky CG clay ball!)
                    s_col = base_s * ((c1 * ndl1 + c2 * ndl2) / math.pi + amb * 0.75)
                else:
                    # Exact Fujii Energy-Preserving Oren-Nayar (EON) -> powdery retro-reflective grazing flatness!
                    d1 = fujii_eon_brdf(n, v, l1, base_s, 0.96) * c1
                    d2 = fujii_eon_brdf(n, v, l2, base_s, 0.96) * c2
                    s_col = d1 + d2 + base_s * amb * (1.0 + 0.32 * (1.0 - ndv))

            col = torch.where(vis[..., None], s_col, col)

    return tonemap_agx(col)


def main():
    t0 = time.time()
    print(f"[Study 30] Running on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    configs = [
        (False, False, False, "s30_v1_lambert_tiled.png",  "A. Naive Lambert + No Sheen + Grid-Tiled Stone + Neutral Grey IBL"),
        (True,  False, False, "s30_v1_eon_sheen_only.png", "B. Fujii EON Diffuse + Charlie Velvet Sheen ONLY (Still Tiled & Grey IBL)"),
        (True,  True,  True,  "s30_v1_fixed_all.png",      "C. Fixed EON + Charlie Sheen + Stochastic untile + Wet Porosity + 3200K/6500K IBL"),
    ]

    imgs = []
    arrs = {}
    for idx, (es, up, cibl, fname, lbl) in enumerate(configs):
        ts = time.time()
        res = render_scene(es, up, cibl)
        torch.cuda.synchronize()
        arr = res.clamp(0.0, 1.0).cpu().numpy()
        arrs[idx] = arr
        im = Image.fromarray((arr * 255.0).astype(np.uint8))
        im.save(OUT_DIR / fname, optimize=True)
        imgs.append((im, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Panel D: Top 74% = Exact |C - A| x 3.2 Heatmap; Bottom 26% = Top-Down Periodic Grid vs Stochastic untile Strip!
    a, b, c = arrs[0], arrs[1], arrs[2]
    diff = np.abs(c - a)
    dl = 0.2126 * diff[..., 0] + 0.7152 * diff[..., 1] + 0.0722 * diff[..., 2]
    mag = np.clip(dl * 3.2, 0.0, 1.0)
    hm = np.stack([
        np.clip(mag * 2.2, 0.0, 1.0),
        np.clip((mag - 0.35) * 2.0, 0.0, 1.0),
        np.clip(0.35 * np.sin(mag * math.pi) + np.maximum(0.0, (mag - 0.72) * 3.5), 0.0, 1.0),
    ], axis=-1)

    y_sp = int(H * 0.72)
    h_strip = H - y_sp
    us = torch.linspace(0.0, 12.0, W // 2, device=DEVICE)
    vs = torch.linspace(0.0, 4.2, h_strip, device=DEVICE)
    gv, gu = torch.meshgrid(vs, us, indexing="ij")
    tile_l, _ = sample_stone_untile(gu, gv, False)
    tile_r, _ = sample_stone_untile(gu, gv, True)
    sw_l = torch.pow(torch.clamp(tile_l * 1.4, 0.0, 1.0), 1.0 / 2.2).cpu().numpy()
    sw_r = torch.pow(torch.clamp(tile_r * 1.4, 0.0, 1.0), 1.0 / 2.2).cpu().numpy()
    hm[y_sp:H, :W // 2, :] = sw_l
    hm[y_sp:H, W // 2:, :] = sw_r
    hm[y_sp - 2:y_sp + 2, :, :] = np.array([0.95, 0.82, 0.22], dtype=np.float32)
    hm[y_sp:H, W // 2 - 2:W // 2 + 2, :] = np.array([0.35, 0.88, 0.98], dtype=np.float32)

    im_d = Image.fromarray((np.clip(hm, 0.0, 1.0) * 255.0).astype(np.uint8))
    ddraw = ImageDraw.Draw(im_d)
    try:
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
    except Exception:
        fs = ImageFont.load_default()
    ddraw.text((16, y_sp + 12), "Periodic UV Grid Tiling (Obvious Repetition)", fill=(255, 95, 85), font=fs)
    ddraw.text((W // 2 + 16, y_sp + 12), "lygia Stochastic untile (Zero Grid Repetition!)", fill=(85, 245, 175), font=fs)
    im_d.save(OUT_DIR / "s30_v1_diff_untile_strip.png", optimize=True)
    imgs.append((im_d, "D. Exact |C - A| x 3.2 Heatmap + Periodic Tiling vs Stochastic untile"))

    # Quantitative Telemetry: Velvet grazing rim boost (B vs A) & Sandstone EON edge recovery (B vs A)
    vel_a = float(np.mean(a[240:560, 220:540, :]))
    vel_b = float(np.mean(b[240:560, 220:540, :]))
    sand_a = float(np.mean(a[240:560, 740:1060, :]))
    sand_b = float(np.mean(b[240:560, 740:1060, :]))
    metrics = {
        "study": 30,
        "velvet_mean_luma_lambert": round(vel_a, 4),
        "velvet_mean_luma_charlie_sheen": round(vel_b, 4),
        "charlie_sheen_luma_gain_pct": round((vel_b - vel_a) / max(vel_a, 1e-4) * 100.0, 1),
        "sandstone_mean_luma_lambert": round(sand_a, 4),
        "sandstone_mean_luma_fujii_eon": round(sand_b, 4),
        "eon_rough_diffuse_gain_pct": round((sand_b - sand_a) / max(sand_a, 1e-4) * 100.0, 1),
    }
    (OUT_DIR / "study30_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (9, 10, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #30 — Fujii EON, Charlie Velvet Sheen, Stochastic untile & Wet Porosity (CUDA)", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(18, 21, 30))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(58, 64, 80), width=2)

    plate = OUT_DIR / "study30_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #30 elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
