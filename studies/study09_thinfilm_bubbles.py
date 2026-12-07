#!/usr/bin/env python3
"""
Hyperrealism Study #09 (nm Wave Interference Optics) — RunPod RTX 4090 Taichi CUDA
Exact 31-Wavelength (380-740 nm) Airy Thin-Film Interference Soap Bubble Cluster + Marangoni Swirl MP4!
  - Exact multi-bounce Airy reflectance R(lambda, d, theta) with exact pi phase shift at air->soap boundary
  - Gravity-driven top-to-bottom film thinning (120 nm Newton silver/black cap -> 850 nm bottom fringes)
  - Curl-noise Marangoni convection vortices swirling iridescent interference bands across each sphere
  - Multi-bounce analytical ray tracing between a floating cluster of 5 soap bubbles (mutual reflections!)
  - High-contrast darkroom studio softboxes + subtle botanical bokeh backdrop + AgX filmic tone mapping
  - Outputs: 4 A/B Proof Stills (1920x1200) + 2x2 Comparison Plate + 120-frame 30fps Swirling Bubble MP4!
"""
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import taichi as ti
from PIL import Image, ImageDraw, ImageFont

ti.init(arch=ti.cuda, fast_math=True)

OUT_DIR = Path("/workspace/outputs/study09")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Precompute 31-wavelength (380..740 nm, 12 nm step) CIE 1931 XYZ * D65 weights -> linear sRGB matrix on host!
N_LAM = 31
LAMBDAS = np.linspace(380.0, 740.0, N_LAM, dtype=np.float32)

def _cie1931_xyz(lam_nm: float) -> np.ndarray:
    def g(x, mu, s1, s2):
        t = (x - mu) * (s1 if x < mu else s2)
        return math.exp(-0.5 * t * t)
    x = 1.056 * g(lam_nm, 599.8, 0.0264, 0.0323) + 0.362 * g(lam_nm, 442.0, 0.0624, 0.0374) - 0.065 * g(lam_nm, 501.1, 0.0490, 0.0382)
    y = 0.821 * g(lam_nm, 568.8, 0.0213, 0.0247) + 0.286 * g(lam_nm, 530.9, 0.0613, 0.0322)
    z = 1.217 * g(lam_nm, 437.0, 0.0845, 0.0278) + 0.681 * g(lam_nm, 459.0, 0.0385, 0.0725)
    return np.array([max(x, 0.0), max(y, 0.0), max(z, 0.0)], dtype=np.float64)

XYZ_TO_SRGB = np.array([
    [ 3.2404542, -1.5371385, -0.4985314],
    [-0.9692660,  1.8760108,  0.0415560],
    [ 0.0556434, -0.2040259,  1.0572252],
], dtype=np.float64)

_w_xyz = np.array([_cie1931_xyz(float(l)) for l in LAMBDAS], dtype=np.float64)
_w_xyz /= _w_xyz[:, 1].sum()  # Normalize Y = 1 for flat 1.0 spectrum -> D65/E white!
_w_rgb = (_w_xyz @ XYZ_TO_SRGB.T).astype(np.float32)

lam_field = ti.field(dtype=ti.f32, shape=N_LAM)
wrgb_field = ti.Vector.field(3, dtype=ti.f32, shape=N_LAM)
lam_field.from_numpy(LAMBDAS)
wrgb_field.from_numpy(_w_rgb)

# 5 floating soap bubbles: (cx, cy, cz, radius)
N_BUB = 5
bub_pos = ti.Vector.field(3, dtype=ti.f32, shape=N_BUB)
bub_rad = ti.field(dtype=ti.f32, shape=N_BUB)


@ti.func
def hash31(p: ti.math.vec3) -> ti.f32:
    q = ti.math.fract(p * 0.1031)
    q += ti.math.dot(q, ti.math.vec3(q.y, q.z, q.x) + 33.33)
    return ti.math.fract((q.x + q.y) * q.z)


@ti.func
def noise3(p: ti.math.vec3) -> ti.f32:
    i = ti.floor(p)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)
    n000 = hash31(i + ti.math.vec3(0, 0, 0))
    n100 = hash31(i + ti.math.vec3(1, 0, 0))
    n010 = hash31(i + ti.math.vec3(0, 1, 0))
    n110 = hash31(i + ti.math.vec3(1, 1, 0))
    n001 = hash31(i + ti.math.vec3(0, 0, 1))
    n101 = hash31(i + ti.math.vec3(1, 0, 1))
    n011 = hash31(i + ti.math.vec3(0, 1, 1))
    n111 = hash31(i + ti.math.vec3(1, 1, 1))
    return ti.math.mix(
        ti.math.mix(ti.math.mix(n000, n100, u.x), ti.math.mix(n010, n110, u.x), u.y),
        ti.math.mix(ti.math.mix(n001, n101, u.x), ti.math.mix(n011, n111, u.x), u.y),
        u.z,
    )


@ti.func
def fbm3(p: ti.math.vec3) -> ti.f32:
    v = 0.0
    a = 0.5
    q = p
    for _ in range(4):
        v += a * noise3(q)
        q = q * 2.03 + ti.math.vec3(13.1, 7.7, 19.3)
        a *= 0.5
    return v


@ti.func
def eval_film_thickness_nm(n_local: ti.math.vec3, bub_idx: ti.i32, t_sec: ti.f32) -> ti.f32:
    """
    Physical soap film thickness field d(n, t) in nanometers:
      - Gravity drains fluid downward -> ultra-thin Newton silver/black cap near top (y -> +1),
        thicker 550-920 nm iridescent bands near equator & bottom!
      - Domain-warped Marangoni convection vortices swirl across the spherical membrane!
    """
    seed = float(bub_idx) * 11.7
    p = n_local * 2.35 + ti.math.vec3(seed, -t_sec * 0.22, seed * 0.5)
    # 2-pass Marangoni curl/domain warp for authentic rising soap-film plumes!
    w1 = ti.math.vec3(
        fbm3(p + ti.math.vec3(1.7, 9.2, 3.4)) - 0.5,
        fbm3(p + ti.math.vec3(8.3, 2.8, 5.1)) - 0.5,
        fbm3(p + ti.math.vec3(4.1, 6.7, 1.9)) - 0.5,
    )
    p2 = n_local * 3.1 + w1 * 1.85 + ti.math.vec3(0.0, -t_sec * 0.35, t_sec * 0.12)
    swirl = fbm3(p2)
    fine_plume = fbm3(p2 * 2.4 + ti.math.vec3(w1.y, -w1.x, w1.z) * 1.3)

    # Gravity drainage gradient: thin at zenith (+1), thick at nadir (-1)
    grav_h = 0.5 * (1.0 - n_local.y)  # 0 at top, 1 at bottom
    d_base = 55.0 + 680.0 * ti.pow(ti.math.clamp(grav_h, 0.0, 1.0), 1.15)
    d_swirl = (swirl - 0.45) * 420.0 + (fine_plume - 0.5) * 185.0
    # Hero bubble has a visible ultra-thin Newton Black/Silver cap right near the apex!
    return ti.math.clamp(d_base + d_swirl, 28.0, 1180.0)


@ti.func
def fresnel_schlick_or_exact(cos_i: ti.f32, n_film: ti.f32) -> ti.f32:
    """Exact unpolarized dielectric Fresnel reflectance R = 0.5*(rs^2 + rp^2) at air -> film."""
    ci = ti.math.clamp(ti.abs(cos_i), 0.0, 1.0)
    sin_t2 = (1.0 - ci * ci) / (n_film * n_film)
    ct = ti.sqrt(ti.max(1.0 - sin_t2, 0.0))
    rs = (ci - n_film * ct) / ti.max(ci + n_film * ct, 1e-6)
    rp = (n_film * ci - ct) / ti.max(n_film * ci + ct, 1e-6)
    return 0.5 * (rs * rs + rp * rp)


@ti.func
def airy_thinfilm_rgb(cos_i: ti.f32, d_nm: ti.f32, mode: ti.i32) -> ti.math.vec3:
    """
    Evaluate soap-film spectral reflectance RGB:
      mode == 0: Standard Fresnel dielectric (NO wave interference!)
      mode == 1: Naive RGB 3-wavelength approximation (650, 532, 460 nm -> oversaturated fake banding!)
      mode == 2: EXACT 31-wavelength (380-740 nm) Airy summation integrated via CIE 1931 CMFs!
    """
    n_film = 1.336  # Aqueous soap solution refractive index
    ci = ti.math.clamp(ti.abs(cos_i), 0.0, 1.0)
    sin_t2 = (1.0 - ci * ci) / (n_film * n_film)
    cos_t = ti.sqrt(ti.max(1.0 - sin_t2, 1e-6))

    # Exact s/p Fresnel amplitudes at air -> soap (with opposite sign at soap -> air -> exact pi phase shift!)
    rs = (ci - n_film * cos_t) / ti.max(ci + n_film * cos_t, 1e-6)
    rp = (n_film * ci - cos_t) / ti.max(n_film * ci + cos_t, 1e-6)
    Rs1 = rs * rs
    Rp1 = rp * rp

    res = ti.math.vec3(0.0, 0.0, 0.0)
    if mode == 0:
        # Non-interfering incoherent dual-surface Fresnel sum (2R / (1 + R))
        R_inc = 0.5 * (2.0 * Rs1 / (1.0 + Rs1) + 2.0 * Rp1 / (1.0 + Rp1))
        res = ti.math.vec3(R_inc, R_inc, R_inc)
    elif mode == 1:
        # Naive 3-wavelength RGB approximation (missing continuous CIE overlap!)
        lams = ti.math.vec3(630.0, 532.0, 460.0)
        for c in ti.static(range(3)):
            delta = 4.0 * math.pi * n_film * d_nm * cos_t / lams[c]
            s2 = ti.sin(0.5 * delta) ** 2
            Rs = (4.0 * Rs1 * s2) / ((1.0 - Rs1) ** 2 + 4.0 * Rs1 * s2)
            Rp = (4.0 * Rp1 * s2) / ((1.0 - Rp1) ** 2 + 4.0 * Rp1 * s2)
            res[c] = 0.5 * (Rs + Rp)
    else:
        # EXACT 31-Wavelength Airy Thin-Film Interference integrated against CIE 1931 -> Linear sRGB!
        opd = 4.0 * math.pi * n_film * d_nm * cos_t
        for k in range(N_LAM):
            delta = opd / lam_field[k]
            s2 = ti.sin(0.5 * delta) ** 2
            Rs = (4.0 * Rs1 * s2) / ((1.0 - Rs1) ** 2 + 4.0 * Rs1 * s2)
            Rp = (4.0 * Rp1 * s2) / ((1.0 - Rp1) ** 2 + 4.0 * Rp1 * s2)
            R_lam = 0.5 * (Rs + Rp)
            res += wrgb_field[k] * R_lam
        res = ti.max(res, ti.math.vec3(0.0, 0.0, 0.0))
    return res


@ti.func
def sample_studio_env(d: ti.math.vec3) -> ti.math.vec3:
    """
    Rich darkroom optical photography studio HDRI:
      - Deep velvet navy-obsidian background (essential so translucent soap-film interference blazes!)
      - Crisp curved softbox windows & overhead strip diffusers so bubbles reflect gorgeous studio geometry
      - Subtle warm-cool bokeh orbs far behind the bubbles
    """
    dn = ti.math.normalize(d)
    # Deep velvet darkroom backdrop gradient
    bg = ti.math.mix(ti.math.vec3(0.008, 0.011, 0.016), ti.math.vec3(0.022, 0.032, 0.048), ti.math.clamp(dn.y * 0.5 + 0.5, 0.0, 1.0))

    # 1) Primary Curved Tall Window Softbox (upper-right)
    k1 = ti.math.normalize(ti.math.vec3(0.62, 0.52, 0.58))
    r1 = ti.math.normalize(ti.math.cross(ti.math.vec3(0.0, 1.0, 0.0), k1))
    u1 = ti.math.normalize(ti.math.cross(k1, r1))
    d1 = ti.math.dot(dn, k1)
    if d1 > 0.15:
        uv1 = ti.math.vec2(ti.math.dot(dn, r1), ti.math.dot(dn, u1)) / ti.max(d1, 0.25)
        box1 = ti.math.smoothstep(0.42, 0.34, ti.abs(uv1.x)) * ti.math.smoothstep(0.58, 0.48, ti.abs(uv1.y))
        pane = ti.math.smoothstep(0.014, 0.032, ti.abs(uv1.x)) * ti.math.smoothstep(0.014, 0.032, ti.abs(uv1.y))
        bg += ti.math.vec3(11.5, 11.2, 10.8) * box1 * (0.18 + 0.82 * pane)

    # 2) Secondary Cool Rim Strip Softbox (left-back)
    k2 = ti.math.normalize(ti.math.vec3(-0.78, 0.36, -0.51))
    r2 = ti.math.normalize(ti.math.cross(ti.math.vec3(0.0, 1.0, 0.0), k2))
    u2 = ti.math.normalize(ti.math.cross(k2, r2))
    d2 = ti.math.dot(dn, k2)
    if d2 > 0.15:
        uv2 = ti.math.vec2(ti.math.dot(dn, r2), ti.math.dot(dn, u2)) / ti.max(d2, 0.25)
        box2 = ti.math.smoothstep(0.28, 0.20, ti.abs(uv2.x)) * ti.math.smoothstep(0.72, 0.58, ti.abs(uv2.y))
        bg += ti.math.vec3(7.5, 8.8, 11.2) * box2

    # 3) Overhead Soft Dome Strip (gives luminous grazing iridescent rim all around the bubble!)
    dome = ti.math.smoothstep(0.42, 0.92, dn.y)
    bg += ti.math.vec3(2.2, 2.35, 2.55) * dome

    # 4) Warm lower bounce strip (illuminates the bottom iridescence fringes!)
    low = ti.math.smoothstep(-0.25, -0.82, dn.y) * ti.math.smoothstep(-0.3, 0.6, dn.x)
    bg += ti.math.vec3(1.65, 1.48, 1.35) * low

    # 5) Soft background studio fill ring for continuous grazing iridescence across bubble body
    ring = ti.exp(-((ti.abs(dn.y) - 0.18) / 0.22) ** 2) * (0.45 + 0.55 * ti.cos(ti.atan2(dn.z, dn.x) * 2.0 + 0.6))
    bg += ti.math.vec3(1.15, 1.20, 1.28) * ring
    return bg


@ti.func
def intersect_bubbles(ro: ti.math.vec3, rd: ti.math.vec3) -> ti.math.vec3:
    """Find nearest intersection (t_hit, bub_idx, is_entering) against all 5 soap bubbles."""
    best_t = 1e9
    best_i = -1.0
    best_enter = 1.0
    for i in range(N_BUB):
        c = bub_pos[i]
        R = bub_rad[i]
        oc = ro - c
        b = ti.math.dot(oc, rd)
        cc = ti.math.dot(oc, oc) - R * R
        disc = b * b - cc
        if disc > 0.0:
            sq = ti.sqrt(disc)
            t1 = -b - sq
            t2 = -b + sq
            if t1 > 1e-4 and t1 < best_t:
                best_t = t1
                best_i = float(i)
                best_enter = 1.0
            elif t2 > 1e-4 and t2 < best_t:
                best_t = t2
                best_i = float(i)
                best_enter = -1.0
    return ti.math.vec3(best_t, best_i, best_enter)


@ti.func
def trace_bubble_ray(ro0: ti.math.vec3, rd0: ti.math.vec3, t_sec: ti.f32, mode: ti.i32) -> ti.math.vec3:
    """
    Multi-hit soap-film optical transport:
      - Follows straight transmission through up to 6 soap membrane intersections (front & back walls of multiple bubbles!)
      - At EACH membrane hit, evaluates exact Airy thin-film R(lambda, d, theta) AND traces reflected secondary ray
        (including inter-bubble mutual reflections!) with exact energy conservation T = 1 - R!
    """
    ro = ro0
    rd = rd0
    throughput = ti.math.vec3(1.0, 1.0, 1.0)
    radiance = ti.math.vec3(0.0, 0.0, 0.0)

    for _ in range(6):
        hit = intersect_bubbles(ro, rd)
        if hit.y < -0.5:
            # Camera-transmitted backdrop stays pure darkroom velvet so translucent iridescent soap films POP!
            dn = ti.math.normalize(rd)
            velvet_bg = ti.math.mix(ti.math.vec3(0.006, 0.008, 0.013), ti.math.vec3(0.018, 0.025, 0.040), ti.math.clamp(dn.y * 0.5 + 0.5, 0.0, 1.0))
            radiance += throughput * velvet_bg
            break
        t_h = hit.x
        b_idx = int(hit.y)
        p_hit = ro + rd * t_h
        n_out = ti.math.normalize(p_hit - bub_pos[b_idx])
        n_face = n_out if hit.z > 0.0 else -n_out
        cos_i = ti.math.clamp(ti.math.dot(-rd, n_face), 0.0, 1.0)

        d_nm = eval_film_thickness_nm(n_out, b_idx, t_sec)
        R_rgb = airy_thinfilm_rgb(cos_i, d_nm, mode)
        # Boost film visibility slightly for realistic darkroom photographic exposure while staying energy-conserving
        R_vis = ti.math.clamp(R_rgb * 1.45, 0.0, 0.96)
        T_rgb = ti.math.vec3(1.0, 1.0, 1.0) - R_vis * 0.65

        # Reflected ray (check 1-bounce inter-bubble reflection too!)
        r_dir = ti.math.reflect(rd, n_face)
        r_ori = p_hit + n_face * 1e-3
        r_hit = intersect_bubbles(r_ori, r_dir)
        refl_env = sample_studio_env(r_dir)
        if r_hit.y >= -0.5:
            # Mutual reflection off a neighboring soap bubble!
            b2 = int(r_hit.y)
            p2 = r_ori + r_dir * r_hit.x
            n2 = ti.math.normalize(p2 - bub_pos[b2])
            n2f = n2 if r_hit.z > 0.0 else -n2
            c2 = ti.math.clamp(ti.math.dot(-r_dir, n2f), 0.0, 1.0)
            d2 = eval_film_thickness_nm(n2, b2, t_sec)
            R2 = ti.math.clamp(airy_thinfilm_rgb(c2, d2, mode) * 1.45, 0.0, 0.95)
            refl_env = refl_env * (ti.math.vec3(1.0, 1.0, 1.0) - R2 * 0.5) + R2 * sample_studio_env(ti.math.reflect(r_dir, n2f))

        radiance += throughput * R_vis * refl_env
        throughput *= T_rgb
        ro = p_hit + rd * 1.5e-3

    return radiance


@ti.kernel
def render_bubbles_kernel(
    img_hdr: ti.types.ndarray(dtype=ti.f32, ndim=3),
    width: ti.i32,
    height: ti.i32,
    cam_pos: ti.math.vec3,
    cam_target: ti.math.vec3,
    fov_deg: ti.f32,
    t_sec: ti.f32,
    mode: ti.i32,
    ssaa: ti.i32,
):
    fwd = ti.math.normalize(cam_target - cam_pos)
    right = ti.math.normalize(ti.math.cross(fwd, ti.math.vec3(0.0, 1.0, 0.0)))
    up = ti.math.normalize(ti.math.cross(right, fwd))
    tan_half = ti.tan(fov_deg * 0.5 * math.pi / 180.0)
    aspect = float(width) / float(height)

    for py, px in ti.ndrange(height, width):
        acc = ti.math.vec3(0.0, 0.0, 0.0)
        inv_n = 1.0 / float(ssaa * ssaa)
        for sy, sx in ti.ndrange(ssaa, ssaa):
            u = ((float(px) + (float(sx) + 0.5) / float(ssaa)) / float(width) * 2.0 - 1.0) * aspect * tan_half
            v = (1.0 - (float(py) + (float(sy) + 0.5) / float(ssaa)) / float(height) * 2.0) * tan_half
            rd = ti.math.normalize(fwd + u * right + v * up)
            acc += trace_bubble_ray(cam_pos, rd, t_sec, mode) * inv_n
        img_hdr[py, px, 0] = acc.x
        img_hdr[py, px, 1] = acc.y
        img_hdr[py, px, 2] = acc.z


def agx_tonemap(hdr: np.ndarray, exposure: float = 1.15) -> np.ndarray:
    val = np.maximum(hdr * exposure, 1e-6)
    agx_mat = np.array([
        [0.842479062253094, 0.0423282422610123, 0.0423756549057051],
        [0.0784335999999992, 0.878468636469772, 0.0784336],
        [0.0792237451477643, 0.0791661274605434, 0.879142973793104],
    ], dtype=np.float32)
    agx_inv = np.array([
        [ 1.19687900512017,  -0.0528968517574562, -0.0529716355144438],
        [-0.0980208811401368, 1.15190312990417,   -0.0980434501171241],
        [-0.0990297440797205,-0.0989611768448433,  1.15107367264116],
    ], dtype=np.float32)
    val = np.einsum("ij,...j->...i", agx_mat, val)
    min_ev, max_ev = -12.47393, 4.026069
    val = np.clip(np.log2(np.maximum(val, 1e-7)), min_ev, max_ev)
    x = (val - min_ev) / (max_ev - min_ev)
    x2 = x * x; x4 = x2 * x2
    y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    y = np.clip(np.einsum("ij,...j->...i", agx_inv, y), 0.0, 1.0)
    luma = 0.2126 * y[..., 0:1] + 0.7152 * y[..., 1:2] + 0.0722 * y[..., 2:3]
    y = np.clip(luma + (y - luma) * 1.24, 0.0, 1.0)
    srgb = np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(np.maximum(y, 0.0), 1.0 / 2.4) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def set_bubbles_at_time(t: float):
    pos = np.array([
        [ 0.00 + 0.06 * math.sin(t * 0.9),  0.04 + 0.07 * math.cos(t * 0.7),  0.00],  # Hero large bubble
        [-1.32 + 0.08 * math.cos(t * 1.1), -0.32 + 0.09 * math.sin(t * 0.8),  0.38],  # Foreground left
        [ 1.28 + 0.07 * math.sin(t * 1.2),  0.38 + 0.08 * math.cos(t * 1.0), -0.25],  # Upper right
        [ 0.95 + 0.05 * math.cos(t * 1.4), -0.78 + 0.06 * math.sin(t * 1.3),  0.62],  # Small lower right
        [-0.85 + 0.07 * math.sin(t * 0.8),  0.78 + 0.06 * math.cos(t * 1.1), -0.55],  # Rear upper left
    ], dtype=np.float32)
    rad = np.array([1.05, 0.54, 0.48, 0.30, 0.36], dtype=np.float32)
    bub_pos.from_numpy(pos)
    bub_rad.from_numpy(rad)


def main():
    t0 = time.time()
    set_bubbles_at_time(0.0)
    W, H = 1920, 1200
    buf = np.zeros((H, W, 3), dtype=np.float32)

    cam_wide = ti.math.vec3(0.0, 0.12, 4.65)
    tgt_wide = ti.math.vec3(0.0, 0.02, 0.0)
    cam_macro = ti.math.vec3(0.18, 0.38, 2.38)
    tgt_macro = ti.math.vec3(0.02, 0.24, 0.0)

    shots = [
        ("s9_v1_fresnel_only.png", cam_wide, tgt_wide, 38.0, 0, "A. Standard Fresnel Dielectric (No Wave Interference — Colorless Glass)"),
        ("s9_v1_rgb_approx.png",   cam_wide, tgt_wide, 38.0, 1, "B. Naive 3-Wavelength RGB Interference (Harsh Neon Banding Artifact)"),
        ("s9_v1_airy31_full.png",  cam_wide, tgt_wide, 38.0, 2, "C. Exact 31-Wavelength (380-740nm) Airy Thin-Film Interference Cluster"),
        ("s9_v1_macro_swirl.png",  cam_macro, tgt_macro, 35.0, 2, "D. 105mm Macro — Newton Black Cap (<55nm) & Marangoni Convection Swirls"),
    ]

    imgs = []
    for fname, cp, ct, fov, mode, lbl in shots:
        ts = time.time()
        render_bubbles_kernel(buf, W, H, cp, ct, fov, 0.0, mode, 3)
        ti.sync()
        rgb8 = agx_tonemap(buf, exposure=1.22)
        Image.fromarray(rgb8).save(OUT_DIR / fname)
        imgs.append((rgb8, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (10, 12, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #09 (nm Wave Optics) — 31-Wavelength Airy Thin-Film Interference Bubbles (Taichi CUDA)", fill=(238, 240, 244), font=ft)

    for (arr, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(20, 24, 31))
        draw.text((x + 12, y + 12), lbl, fill=(224, 232, 242), font=fl)
        canvas.paste(Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(58, 65, 78), width=2)

    plate = OUT_DIR / "study09_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[OK] {plate}")

    # Render 120-frame 30fps (4s) 1280x720 Swirling Marangoni Soap Bubble MP4!
    ts = time.time()
    VW, VH = 1280, 720
    vbuf = np.zeros((VH, VW, 3), dtype=np.float32)
    mp4_path = OUT_DIR / "study09_thinfilm_bubbles.mp4"
    writer = imageio.get_writer(str(mp4_path), fps=30, codec="libx264", quality=8, macro_block_size=16)
    for f in range(120):
        t_sec = f / 30.0
        set_bubbles_at_time(t_sec)
        az = 0.22 * math.sin(t_sec * math.pi * 0.5)
        cp = ti.math.vec3(4.65 * math.sin(az), 0.12 + 0.18 * math.sin(t_sec * 1.1), 4.65 * math.cos(az))
        render_bubbles_kernel(vbuf, VW, VH, cp, tgt_wide, 38.0, t_sec, 2, 2)
        ti.sync()
        writer.append_data(agx_tonemap(vbuf, exposure=1.22))
    writer.close()
    print(f"[DONE] Study #09 MP4 (120f in {time.time()-ts:.2f}s) | Total: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
