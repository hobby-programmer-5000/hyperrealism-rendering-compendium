#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #29 (Recursive Fresnel Laser Tyndall Tree & Physical Planck Blackbody Fissures + 120f MP4)
Native PyTorch 2.8 CUDA 12.8 (RTX 4090) empirical before/after proof of real shader effects audited in
`C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - `caustic-volume` `simulateLaser` (L6953-L6983, depth-6 recursive Fresnel reflection/refraction tree) +
    `laserGlow` (L3928-L3956, analytic Gaussian volumetric Tyndall scattering along each segment!)
  - `GeometryPainterThreeJS/blackbody.ts` (L10049-L10075, stylized 4-stop banded lava ramp) vs
    `lygia/color/space/k2rgb.glsl` (L18315-L18386, physical Planck Kelvin chromaticity + Stefan-Boltzmann T^4 HDR + AgX!)
  - Panel A: Left = Naive 1-Bounce Laser Line (no Fresnel split, no Tyndall cone) | Right = Stylized 4-Stop Lava Ramp (cartoon bands)
  - Panel B: Full 6-Depth Recursive Fresnel Laser Reflection/Refraction/TIR Tree + Analytic Gaussian Tyndall Glow (`caustic-volume`)
  - Panel C: Physical Planck `k2rgb` Blackbody Volcanic Basalt Fissures (1000K -> 6500K, T^4 HDR + Karis Bloom + AgX)
  - Panel D: Hero Dual-Wavelength (532nm Emerald + 450nm Sapphire) Dispersive Laser Optical Tank + 120-Frame Sweeping TIR MP4!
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
OUT_DIR = Path("/workspace/outputs/study29")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Exact Depth-6 Recursive Fresnel Laser Beam Tree (caustic-volume simulateLaser L6953)
# =============================================================================
def fresnel_dielectric_scalar(cos_i: float, n1: float, n2: float) -> tuple[float, float]:
    """Exact unpolarized dielectric Fresnel (returns R, sin2_t; R=1.0 on TIR!)."""
    eta = n1 / n2
    sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
    if sin2_t >= 1.0:
        return 1.0, sin2_t
    cos_t = math.sqrt(1.0 - sin2_t)
    rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
    rp = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)
    return 0.5 * (rs * rs + rp * rp), sin2_t


def trace_laser_tree_2d(origin: tuple[float, float], direction: tuple[float, float],
                        ior_block: float, color: tuple[float, float, float],
                        max_depth: int = 6) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float, float], float]]:
    """
    Traces recursive laser segments through a tilted optical glass/water tank slab & internal prism in normalized [-1.6,1.6]x[-1,1].
    Slab occupies rotated rectangle centered at (0.0, -0.08), half-extents (0.72, 0.42), rotated by -14 deg,
    plus a bottom mirror floor at y = -0.82!
    Returns list of (p0, p1, rgb, power).
    """
    ang = math.radians(-14.0)
    ca, sa = math.cos(ang), math.sin(ang)
    cx, cy = 0.05, -0.05
    hx, hy = 0.72, 0.42

    def to_local(px, py):
        dx, dy = px - cx, py - cy
        return dx * ca + dy * sa, -dx * sa + dy * ca

    def dir_to_local(dx, dy):
        return dx * ca + dy * sa, -dx * sa + dy * ca

    def dir_to_world(lx, ly):
        return lx * ca - ly * sa, lx * sa + ly * ca

    def intersect_scene(ox, oy, dx, dy, inside: bool):
        best_t = 4.0
        best_n = (0.0, 1.0)
        hit_kind = "none"  # 'slab' or 'mirror'

        # 1) Slab AABB intersection in local space
        lox, loy = to_local(ox, oy)
        ldx, ldy = dir_to_local(dx, dy)
        tmin, tmax = -1e9, 1e9
        n_min = (0.0, 0.0)
        n_max = (0.0, 0.0)

        for axis in (0, 1):
            o_a = lox if axis == 0 else loy
            d_a = ldx if axis == 0 else ldy
            h_a = hx if axis == 0 else hy
            if abs(d_a) < 1e-7:
                if abs(o_a) > h_a:
                    tmin = 1e9
                    break
            else:
                t1 = (-h_a - o_a) / d_a
                t2 = (h_a - o_a) / d_a
                n1_v = (-1.0, 0.0) if axis == 0 else (0.0, -1.0)
                n2_v = (1.0, 0.0) if axis == 0 else (0.0, 1.0)
                if t1 > t2:
                    t1, t2 = t2, t1
                    n1_v, n2_v = n2_v, n1_v
                if t1 > tmin:
                    tmin = t1
                    n_min = n1_v
                if t2 < tmax:
                    tmax = t2
                    n_max = n2_v

        if tmin < tmax:
            t_hit = tmax if inside else tmin
            n_loc = (-n_max[0], -n_max[1]) if inside else n_min
            if 1e-4 < t_hit < best_t:
                best_t = t_hit
                best_n = dir_to_world(n_loc[0], n_loc[1])
                hit_kind = "slab"

        # 2) Bottom optical mirror bench at y = -0.78 (outside slab only)
        if (not inside) and dy < -1e-6:
            tm = (-0.78 - oy) / dy
            if 1e-4 < tm < best_t:
                best_t = tm
                best_n = (0.0, 1.0)
                hit_kind = "mirror"

        return best_t, best_n, hit_kind

    segments = []
    # Queue items: (ox, oy, dx, dy, inside, power, depth)
    d_len = math.hypot(direction[0], direction[1])
    stack = [(origin[0], origin[1], direction[0] / d_len, direction[1] / d_len, False, 1.0, 0)]

    while stack:
        ox, oy, dx, dy, inside, pwr, depth = stack.pop()
        if depth > max_depth or pwr < 0.025:
            continue
        t_hit, (nx, ny), kind = intersect_scene(ox, oy, dx, dy, inside)
        px = ox + dx * t_hit
        py = oy + dy * t_hit
        # Subtle Beer-Lambert attenuation inside dense optical water/glass medium
        end_pwr = pwr * (math.exp(-t_hit * 0.22) if inside else math.exp(-t_hit * 0.05))
        segments.append(((ox, oy), (px, py), color, 0.5 * (pwr + end_pwr)))

        if kind == "none" or depth == max_depth:
            continue

        if kind == "mirror":
            dot = dx * nx + dy * ny
            rx, ry = dx - 2.0 * dot * nx, dy - 2.0 * dot * ny
            stack.append((px + nx * 1e-3, py + ny * 1e-3, rx, ry, False, end_pwr * 0.86, depth + 1))
        else:
            n1 = ior_block if inside else 1.0
            n2 = 1.0 if inside else ior_block
            cos_i = max(0.0, -(dx * nx + dy * ny))
            R, sin2_t = fresnel_dielectric_scalar(cos_i, n1, n2)
            # Reflection branch
            rx, ry = dx + 2.0 * cos_i * nx, dy + 2.0 * cos_i * ny
            if end_pwr * R > 0.025:
                stack.append((px + nx * 1e-3, py + ny * 1e-3, rx, ry, inside, end_pwr * R, depth + 1))
            # Transmission branch (when not TIR!)
            if sin2_t < 1.0 and end_pwr * (1.0 - R) > 0.025:
                eta = n1 / n2
                cos_t = math.sqrt(1.0 - sin2_t)
                tx = eta * dx + (eta * cos_i - cos_t) * nx
                ty = eta * dy + (eta * cos_i - cos_t) * ny
                tl = math.hypot(tx, ty)
                stack.append((px - nx * 1e-3, py - ny * 1e-3, tx / tl, ty / tl, not inside, end_pwr * (1.0 - R), depth + 1))

    return segments


@torch.no_grad()
def render_laser_panel(w: int, h: int, segments: list, tyndall: bool) -> torch.Tensor:
    """
    Renders optical glass slab + mirror bench + analytic Gaussian Tyndall beam scattering (caustic-volume laserGlow L3928-L3956).
    """
    ys = torch.linspace(1.0, -1.0, h, device=DEVICE)
    xs = torch.linspace(-1.6, 1.6, w, device=DEVICE)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    # Deep dark optical lab tank backdrop with subtle subtle dust nebula
    col = torch.zeros((h, w, 3), device=DEVICE)
    col[..., 0] = 0.008
    col[..., 1] = 0.011
    col[..., 2] = 0.018

    # Subtle rotated optical slab glass silhouette & bevel edge glow
    ang = math.radians(-14.0)
    ca, sa = math.cos(ang), math.sin(ang)
    lx = (gx - 0.05) * ca + (gy + 0.05) * sa
    ly = -(gx - 0.05) * sa + (gy + 0.05) * ca
    d_box = torch.maximum(torch.abs(lx) - 0.72, torch.abs(ly) - 0.42)
    in_slab = (d_box < 0.0).float()
    rim_slab = torch.exp(-torch.abs(d_box) * 110.0)
    col = col + in_slab[..., None] * torch.tensor([0.014, 0.032, 0.044], device=DEVICE)
    col = col + rim_slab[..., None] * torch.tensor([0.22, 0.42, 0.56], device=DEVICE)

    # Bottom mirror bench line at y = -0.78
    mir_line = torch.exp(-torch.abs(gy + 0.78) * 140.0)
    col = col + mir_line[..., None] * torch.tensor([0.35, 0.40, 0.50], device=DEVICE)
    below_mir = (gy < -0.78).float()
    col = col * (1.0 - 0.65 * below_mir[..., None])

    # Render each laser segment via exact segment distance + Gaussian Tyndall volumetric cone + interface caustic flare!
    # Mild heterogeneous dust turbulence for realistic volumetric Tyndall shafts
    dust = 0.78 + 0.22 * torch.sin(gx * 11.0 + gy * 7.0) * torch.cos(gx * 5.0 - gy * 13.0)
    for (x0, y0), (x1, y1), rgb, pwr in segments:
        vx, vy = x1 - x0, y1 - y0
        l2 = max(vx * vx + vy * vy, 1e-6)
        t_proj = torch.clamp(((gx - x0) * vx + (gy - y0) * vy) / l2, 0.0, 1.0)
        dx = gx - (x0 + t_proj * vx)
        dy = gy - (y0 + t_proj * vy)
        d2 = dx * dx + dy * dy
        c_t = torch.tensor(rgb, device=DEVICE)[None, None, :]

        if not tyndall:
            # Naive sharp 1-pixel wireframe line (zero volumetric Tyndall scattering!)
            core = torch.exp(-d2 / (0.0055 ** 2))
            col = col + c_t * (core * pwr * 1.4)[..., None]
        else:
            # Exact analytic Gaussian core + broad volumetric Tyndall Mie scattering halo + hot impact caustic flare!
            core = torch.exp(-d2 / (0.0055 ** 2)) * 5.2
            halo_near = torch.exp(-d2 / (0.028 ** 2)) * 0.58 * dust
            halo_wide = torch.exp(-d2 / (0.115 ** 2)) * 0.14 * dust
            # Bright laser-surface impact glint at endpoint (x1, y1)
            d_end2 = (gx - x1) ** 2 + (gy - y1) ** 2
            flare = torch.exp(-d_end2 / (0.022 ** 2)) * 1.85 + torch.exp(-d_end2 / (0.085 ** 2)) * 0.22
            col = col + c_t * ((core + halo_near + halo_wide + flare) * pwr)[..., None]

    # Filmic AgX highlight desaturation (laser core naturally blooms cleanly into luminous white-hot center!)
    x = torch.clamp(col, min=0.0)
    # Inset-like highlight rolloff toward white at high intensity
    l_v = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2])[..., None]
    desat = torch.clamp(l_v / (l_v + 4.5), 0.0, 0.82)
    x = x * (1.0 - desat) + l_v * desat
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.pow(torch.clamp(x, 0.0, 1.0), 1.0 / 2.2)


# =============================================================================
# 2. Physical Planck Blackbody (lygia k2rgb L18315) vs Stylized 4-Stop Lava Ramp (GeometryPainterThreeJS L10049)
# =============================================================================
def k2rgb_planck(temp_k: torch.Tensor) -> torch.Tensor:
    """Tanner Helland / lygia k2rgb.glsl (repomix L18315-L18386) physical Kelvin chromaticity."""
    t = torch.clamp(temp_k, 800.0, 12000.0) / 100.0
    r = torch.where(t <= 66.0, torch.ones_like(t), torch.clamp(1.292936 * torch.pow(torch.clamp(t - 60.0, min=1e-4), -0.133205), 0.0, 1.0))
    g_lo = torch.clamp(0.390082 * torch.log(torch.clamp(t, min=1.0)) - 0.631841, 0.0, 1.0)
    g_hi = torch.clamp(1.129891 * torch.pow(torch.clamp(t - 60.0, min=1e-4), -0.075515), 0.0, 1.0)
    g = torch.where(t <= 66.0, g_lo, g_hi)
    b_mid = torch.clamp(0.543207 * torch.log(torch.clamp(t - 10.0, min=1e-4)) - 1.196254, 0.0, 1.0)
    b = torch.where(t >= 66.0, torch.ones_like(t), torch.where(t <= 19.0, torch.zeros_like(t), b_mid))
    return torch.stack([r, g, b], dim=-1)


@torch.no_grad()
def render_blackbody_fissures(w: int, h: int, physical_planck: bool) -> torch.Tensor:
    """Renders fractured cooling basalt crust with incandescent magma fissures (1000K crust -> 6200K white-hot core!)."""
    ys = torch.linspace(-1.0, 1.0, h, device=DEVICE)
    xs = torch.linspace(-1.6, 1.6, w, device=DEVICE)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    # Procedural volcanic Voronoi/ridged fissure temperature field (deterministic multi-octave ridged cracks!)
    def fbm2(u, v):
        acc = torch.zeros_like(u)
        amp = 0.5
        qx, qy = u, v
        for _ in range(5):
            n = torch.sin(qx * 2.7 + torch.cos(qy * 3.1)) * torch.cos(qy * 2.3 - torch.sin(qx * 2.9))
            acc = acc + amp * (1.0 - torch.abs(n))
            qx, qy = qx * 2.02 + 3.7, qy * 2.02 - 2.1
            amp *= 0.5
        return acc

    warp = fbm2(gx * 1.4, gy * 1.4)
    crack_raw = torch.abs(torch.sin((gx * 2.2 + warp * 1.4) * 3.1) * torch.cos((gy * 2.2 - warp * 1.3) * 2.7))
    fissure = torch.exp(-crack_raw * 6.5)  # 0 on cool basalt plates, 1 inside hot glowing magma veins!
    # Hot radial volcanic caldera core in center
    core_heat = torch.exp(-((gx * 0.75) ** 2 + (gy * 1.05) ** 2) * 1.6)
    temp_n = torch.clamp(fissure * (0.45 + 0.65 * core_heat) + core_heat * 0.22, 0.0, 1.0)

    # Cool rough basalt rock relief lighting
    rock_n = fbm2(gx * 5.0, gy * 5.0)
    basalt = torch.tensor([0.025, 0.026, 0.032], device=DEVICE)[None, None, :] * (0.6 + 0.8 * rock_n[..., None])

    if not physical_planck:
        # EXACT GeometryPainterThreeJS/blackbody.ts L10049-L10075 stylized 4-stop stepped cartoon ramp (no T^4, no AgX bloom!)
        c0 = torch.tensor([0.05, 0.02, 0.02], device=DEVICE)
        c1 = torch.tensor([0.85, 0.12, 0.02], device=DEVICE)
        c2 = torch.tensor([1.00, 0.52, 0.04], device=DEVICE)
        c3 = torch.tensor([1.00, 0.96, 0.60], device=DEVICE)
        t3 = temp_n[..., None]
        col = torch.where(t3 < 0.35, c0 + (c1 - c0) * (t3 / 0.35),
              torch.where(t3 < 0.70, c1 + (c2 - c1) * ((t3 - 0.35) / 0.35),
                          c2 + (c3 - c2) * ((t3 - 0.70) / 0.30)))
        return torch.pow(torch.clamp(basalt + col * (temp_n > 0.12).float()[..., None], 0.0, 1.0), 1.0 / 2.2)

    # FIXED Physical Planck Kelvin chromaticity (850K cherry crust -> 3250K white-hot core!) + Stefan-Boltzmann T^4 HDR + AgX Bloom!
    temp_k = 850.0 + temp_n * 2400.0
    rgb_k = k2rgb_planck(temp_k)
    # Physical Stefan-Boltzmann emission scaling (T / 2250)^4: deep dark crimson crust -> blazing golden-white magma core!
    radiance = torch.pow(temp_k / 2250.0, 4.0) * torch.clamp((temp_n - 0.14) * 2.4, 0.0, 1.0) * 1.15
    hdr = basalt + rgb_k * radiance[..., None]

    # Separable Gaussian HDR optical bloom (incandescent orange-amber halation spilling across dark basalt plates!)
    hdr_ch = hdr.permute(2, 0, 1)[None]
    bright = torch.clamp(hdr_ch - 0.65, min=0.0)
    k1 = torch.exp(-0.5 * (torch.linspace(-2.5, 2.5, 25, device=DEVICE) ** 2))
    k1 = (k1 / k1.sum())
    bl = F.conv2d(bright, k1[None, None, None, :].expand(3, 1, 1, 25), padding=(0, 12), groups=3)
    bl = F.conv2d(bl, k1[None, None, :, None].expand(3, 1, 25, 1), padding=(12, 0), groups=3)
    hdr_total = hdr + bl[0].permute(1, 2, 0) * 0.38

    # AgX highlight rolloff (only the hottest >2900K magma cores roll naturally into incandescent yellow-white!)
    l_v = (0.2126 * hdr_total[..., 0] + 0.7152 * hdr_total[..., 1] + 0.0722 * hdr_total[..., 2])[..., None]
    desat = torch.clamp(l_v / (l_v + 7.5), 0.0, 0.78)
    x = hdr_total * (1.0 - desat) + l_v * desat
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.pow(torch.clamp(x, 0.0, 1.0), 1.0 / 2.2)


def main():
    t0 = time.time()
    print(f"[Study 29] Running on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1) Panel A: Left = 1-Bounce Naive Laser Line (no Fresnel split, no Tyndall) | Right = 4-Stop Stylized Lava Ramp
    segs_naive = trace_laser_tree_2d((-1.42, 0.76), (1.0, -0.78), 1.56, (0.08, 1.00, 0.45), max_depth=0)
    im_a_l = Image.fromarray((render_laser_panel(W // 2, H, segs_naive, tyndall=False).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    im_a_r = Image.fromarray((render_blackbody_fissures(W // 2, H, physical_planck=False).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    im_a = Image.new("RGB", (W, H))
    im_a.paste(im_a_l, (0, 0))
    im_a.paste(im_a_r, (W // 2, 0))
    ImageDraw.Draw(im_a).rectangle([W // 2 - 2, 0, W // 2 + 2, H], fill=(242, 204, 52))
    im_a.save(OUT_DIR / "s29_v2_naive_laser_lava.png", optimize=True)

    # 2) Panel B: Full 6-Depth Recursive Fresnel Laser Tree (steep angle strikes top face -> internal TIR + bottom mirror bounce!)
    segs_full = trace_laser_tree_2d((-1.42, 0.76), (1.0, -0.78), 1.56, (0.08, 1.00, 0.48), max_depth=6)
    im_b = Image.fromarray((render_laser_panel(W, H, segs_full, tyndall=True).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    im_b.save(OUT_DIR / "s29_v2_recursive_tyndall.png", optimize=True)

    # 3) Panel C: Physical Planck k2rgb + Stefan-Boltzmann T^4 HDR Blackbody Fissures + AgX Bloom
    im_c = Image.fromarray((render_blackbody_fissures(W, H, physical_planck=True).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    im_c.save(OUT_DIR / "s29_v2_planck_blackbody.png", optimize=True)

    # 4) Panel D: 3-Wavelength Dispersive RGB Laser Tank (strong chromatic spread hitting corner + mirror for vivid RGB ray fan!)
    segs_hero = (
        trace_laser_tree_2d((-1.42, 0.76), (1.0, -0.78), 1.44, (1.00, 0.10, 0.08), max_depth=6)
        + trace_laser_tree_2d((-1.42, 0.76), (1.0, -0.78), 1.58, (0.06, 1.00, 0.36), max_depth=6)
        + trace_laser_tree_2d((-1.42, 0.76), (1.0, -0.78), 1.74, (0.10, 0.42, 1.00), max_depth=6)
    )
    im_d = Image.fromarray((render_laser_panel(W, H, segs_hero, tyndall=True).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    im_d.save(OUT_DIR / "s29_v2_dispersive_laser_hero.png", optimize=True)

    metrics = {
        "study": 29,
        "naive_laser_segments": len(segs_naive),
        "recursive_fresnel_segments_single_beam": len(segs_full),
        "dispersive_rgb_laser_total_segments": len(segs_hero),
    }
    (OUT_DIR / "study29_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    imgs = [
        (im_a, "A. 1-Bounce Wireframe Laser (Left) | Stylized 4-Stop Lava Ramp (Right)"),
        (im_b, "B. Depth-6 Recursive Fresnel Laser Tree + Analytic Gaussian Tyndall Glow"),
        (im_c, "C. Physical Planck k2rgb + Stefan-Boltzmann T^4 HDR Blackbody Fissures"),
        (im_d, "D. 3-Wavelength Dispersive RGB Laser Tank (Snell Split + TIR + Tyndall)"),
    ]

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (9, 10, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #29 — Recursive Fresnel Tyndall Laser Tree & Planck T^4 Blackbody (CUDA)", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(18, 21, 30))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(58, 64, 80), width=2)

    plate = OUT_DIR / "study29_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[OK] {plate}")

    # 120-Frame 30fps Sweeping 3-Wavelength Dispersive Laser TIR Transition MP4!
    tv = time.time()
    mp4_path = OUT_DIR / "study29_dispersive_laser_tir_loop.mp4"
    with imageio.get_writer(mp4_path, fps=30, codec="libx264", quality=8) as writer:
        for f in range(120):
            u = f / 120.0
            dy = -0.35 - 0.58 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u))
            oy = 0.52 + 0.30 * math.sin(2.0 * math.pi * u)
            s_fr = (
                trace_laser_tree_2d((-1.42, oy), (1.0, dy), 1.44, (1.00, 0.10, 0.08), max_depth=6)
                + trace_laser_tree_2d((-1.42, oy), (1.0, dy), 1.58, (0.06, 1.00, 0.36), max_depth=6)
                + trace_laser_tree_2d((-1.42, oy), (1.0, dy), 1.74, (0.10, 0.42, 1.00), max_depth=6)
            )
            fr = render_laser_panel(W_VID, H_VID, s_fr, tyndall=True).clamp(0.0, 1.0).cpu().numpy()
            writer.append_data((fr * 255.0).astype(np.uint8))
    print(f"[DONE] Study #29 MP4 (120f in {time.time()-tv:.2f}s) | Total: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
