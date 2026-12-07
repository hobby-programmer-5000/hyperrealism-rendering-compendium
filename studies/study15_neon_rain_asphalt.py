#!/usr/bin/env python3
"""
Hyperrealism Study #15 (cm-m Urban Wetness & Capillary Wave Optics) — RunPod RTX 4090 Taichi CUDA
Jensen, Legakis & Dorsey (1999) Wet Porous Asphalt + Expanding Interfering Raindrop Ripples + Tokyo Neon Reflections!
  - Multi-scale porous tarmac aggregate heightfield with natural wheel-rut drainage puddles
  - Exact Jensen (1999) wet porosity darkening (water fills micro-pores -> diffuse albedo drops ~3.2x,
    specular switches from broad rough mineral lobe to razor-sharp air-water Fresnel F0=0.02 -> 1.0 grazing!)
  - 32 simultaneous expanding, damped capillary raindrop ripple rings interfering across every puddle!
  - Subtle floating motor-oil thin-film iridescence along puddle margins
  - High-contrast Tokyo rainy night neon signs (cyan, magenta, warm sodium-amber, crimson taillights)
    + physical optical bloom streaks + AgX filmic tone mapping
  - Outputs: 4 A/B Proof Stills (1920x1200) + 2x2 Comparison Plate + 120-frame 30fps Rainy Neon Street MP4!
"""
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import taichi as ti
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

ti.init(arch=ti.cuda, fast_math=True)

OUT_DIR = Path("/workspace/outputs/study15")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@ti.func
def hash21(p: ti.math.vec2) -> ti.f32:
    q = ti.math.fract(p * ti.math.vec2(127.1, 311.7))
    q += ti.math.dot(q, q + 34.53)
    return ti.math.fract(q.x * q.y)


@ti.func
def hash22(p: ti.math.vec2) -> ti.math.vec2:
    n = ti.math.vec2(
        ti.math.dot(p, ti.math.vec2(127.1, 311.7)),
        ti.math.dot(p, ti.math.vec2(269.5, 183.3)),
    )
    return ti.math.fract(ti.sin(n) * 43758.5453)


@ti.func
def vnoise2(p: ti.math.vec2) -> ti.f32:
    i = ti.floor(p)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)
    a = hash21(i)
    b = hash21(i + ti.math.vec2(1.0, 0.0))
    c = hash21(i + ti.math.vec2(0.0, 1.0))
    d = hash21(i + ti.math.vec2(1.0, 1.0))
    return ti.math.mix(ti.math.mix(a, b, u.x), ti.math.mix(c, d, u.x), u.y)


@ti.func
def fbm4(p: ti.math.vec2) -> ti.f32:
    v = 0.0
    a = 0.5
    q = p
    for _ in range(4):
        v += a * vnoise2(q)
        q = ti.math.vec2(q.x * 1.62 - q.y * 1.22, q.x * 1.22 + q.y * 1.62) + ti.math.vec2(17.3, 9.1)
        a *= 0.5
    return v


@ti.func
def eval_asphalt_and_puddle(xz: ti.math.vec2) -> ti.math.vec3:
    """
    Evaluate porous tarmac surface at world (x, z) meters:
      Returns vec3(macro_puddle_depth, aggregate_height, painted_line_mask).
    """
    # Natural road camber + two sunken tire ruts + organic puddle depressions
    rut = -0.18 * ti.exp(-((xz.x + 1.35) / 0.85) ** 2) - 0.16 * ti.exp(-((xz.x - 1.45) / 0.92) ** 2)
    macro_h = 0.52 * fbm4(xz * 0.28 + ti.math.vec2(4.2, -1.7)) + rut + 0.14 * fbm4(xz * 1.1)

    # Organic rotated multi-octave basalt tarmac gravel (zero square texel grid in extreme grazing foreground!)
    r1 = ti.math.vec2(xz.x * 0.80 - xz.y * 0.60, xz.x * 0.60 + xz.y * 0.80)
    r2 = ti.math.vec2(xz.x * 0.42 + xz.y * 0.91, -xz.x * 0.91 + xz.y * 0.42)
    gravel_c = vnoise2(r1 * 24.0) * 0.50 + vnoise2(r2 * 58.0) * 0.32 + vnoise2(xz * 115.0 + ti.math.vec2(4.1, 7.3)) * 0.18
    crack_n = ti.abs(fbm4(xz * 1.6 + ti.math.vec2(8.1, 3.4)) - 0.5)
    crack = 1.0 - ti.math.smoothstep(0.0, 0.022, crack_n)
    agg_h = gravel_c - crack * 0.45

    water_level = 0.255
    puddle_depth = water_level - (macro_h + agg_h * 0.055)

    # Faded worn white/yellow road lane stripe near x = 0.0 (shows realistic wear & wet sheen!)
    dash = ti.math.smoothstep(0.0, 0.08, ti.sin(xz.y * 0.95) + 0.15)
    stripe = ti.math.smoothstep(0.11, 0.075, ti.abs(xz.x + 0.05)) * dash * ti.math.smoothstep(0.32, 0.65, gravel_c)
    return ti.math.vec3(puddle_depth, agg_h, stripe)


@ti.func
def eval_raindrop_ripples(xz: ti.math.vec2, t_sec: ti.f32) -> ti.math.vec2:
    """
    Evaluate exact analytic normal perturbation (dh/dx, dh/dz) from 2 tiled layers of expanding,
    damped capillary raindrop impact rings interfering across the puddle surface!
    """
    dhx = 0.0
    dhz = 0.0
    for layer in ti.static(range(2)):
        cell_scale = 1.35 if layer == 0 else 2.25
        p = xz * cell_scale + ti.math.vec2(float(layer) * 19.3, float(layer) * 7.1)
        ci = ti.floor(p)
        for dy in ti.static(range(-1, 2)):
            for dx in ti.static(range(-1, 2)):
                nc = ci + ti.math.vec2(float(dx), float(dy))
                rnd = hash22(nc + ti.math.vec2(float(layer) * 41.7, 13.3))
                # Drop lifetime cycle (period ~1.35s, staggered per cell)
                period = 1.25 + 0.65 * rnd.x
                age = ti.math.fract(t_sec / period + rnd.y) * period
                if age > 0.02 and age < 1.15:
                    center = nc + ti.math.vec2(0.18, 0.18) + 0.64 * hash22(nc + ti.math.vec2(9.1, 27.4))
                    dp = (p - center) / cell_scale  # meters
                    r = ti.math.length(dp)
                    # Expanding capillary wave front: radius grows at v = 0.72 m/s
                    r_front = age * 0.72
                    dr_w = r - r_front
                    if r > 0.005 and ti.abs(dr_w) < 0.24:
                        env = ti.exp(-dr_w * dr_w * 95.0) * ti.exp(-age * 2.4) * ti.math.smoothstep(0.0, 0.06, age)
                        # Multi-ring capillary oscillation behind front
                        k_w = 54.0 if layer == 0 else 72.0
                        slope = -env * 0.095 * ti.cos(dr_w * k_w) * (1.0 - 0.35 * float(layer))
                        dhx += slope * (dp.x / r)
                        dhz += slope * (dp.y / r)
    return ti.math.vec2(dhx, dhz)


@ti.func
def sample_tokyo_night_env(d: ti.math.vec3) -> ti.math.vec3:
    """
    Deep Midnight Blade-Runner / Rainy Tokyo Street Environment (high-contrast obsidian night sky + vivid saturated neon!):
    """
    dn = ti.math.normalize(d)
    hor = ti.exp(-ti.abs(dn.y) * 9.5)
    col = ti.math.vec3(0.002, 0.003, 0.007) + hor * ti.math.vec3(0.012, 0.018, 0.036)

    if dn.z < -0.05:
        u = dn.x / (-dn.z)
        v = dn.y / (-dn.z)

        # Dark architectural skyscraper canyon silhouettes framing the rainy alley!
        bldg_mask = ti.math.smoothstep(0.24, 0.32, ti.abs(u))
        # Subtle lit skyscraper office window dots on dark building facades
        wx = ti.math.fract(u * 18.0)
        wy = ti.math.fract(v * 26.0)
        win_rnd = hash21(ti.floor(ti.math.vec2(u * 18.0, v * 26.0)))
        win_on = ti.math.smoothstep(0.84, 0.86, win_rnd) * ti.math.smoothstep(0.22, 0.18, ti.abs(wx - 0.5)) * ti.math.smoothstep(0.26, 0.20, ti.abs(wy - 0.5))
        col = col * (1.0 - bldg_mask * 0.85) + bldg_mask * win_on * ti.math.vec3(0.55, 0.42, 0.25)

        # 1) Left-side tall vertical Electric Cyan Neon Sign (saturated vivid cyan!)
        s1 = ti.math.smoothstep(0.11, 0.075, ti.abs(u + 0.54)) * ti.math.smoothstep(0.38, 0.32, ti.abs(v - 0.52))
        bars1 = 0.45 + 0.55 * ti.sin(v * 42.0) * ti.cos(u * 48.0)
        col += ti.math.vec3(0.04, 2.8, 5.2) * s1 * (0.35 + 0.65 * bars1)
        d_s1 = ti.math.length(ti.math.vec2(u + 0.54, v - 0.52))
        col += ti.math.vec3(0.008, 0.14, 0.28) * ti.exp(-d_s1 * d_s1 * 22.0)

        # 2) Right-side Hot Magenta / Neon Crimson Vertical Billboard
        s2 = ti.math.smoothstep(0.12, 0.08, ti.abs(u - 0.58)) * ti.math.smoothstep(0.34, 0.28, ti.abs(v - 0.46))
        bars2 = 0.45 + 0.55 * ti.sin(v * 36.0 + 1.2)
        col += ti.math.vec3(5.6, 0.10, 1.95) * s2 * (0.35 + 0.65 * bars2)
        d_s2 = ti.math.length(ti.math.vec2(u - 0.58, v - 0.46))
        col += ti.math.vec3(0.24, 0.015, 0.11) * ti.exp(-d_s2 * d_s2 * 20.0)

        # 3) Mid-left Warm Golden Izakaya Lantern Strip
        s3 = ti.math.smoothstep(0.19, 0.14, ti.abs(u + 0.24)) * ti.math.smoothstep(0.065, 0.04, ti.abs(v - 0.25))
        col += ti.math.vec3(4.8, 1.85, 0.12) * s3
        d_s3 = ti.math.length(ti.math.vec2((u + 0.24) * 0.8, v - 0.25))
        col += ti.math.vec3(0.22, 0.085, 0.008) * ti.exp(-d_s3 * d_s3 * 28.0)

        # 4) Overhead Sodium-Amber Streetlamps receding into dark midnight mist!
        for k in ti.static(range(4)):
            lx = -0.78 if (k % 2 == 0) else 0.82
            ly = 0.78 - float(k) * 0.15
            sc = 1.0 + float(k) * 0.42
            dl = ti.math.length(ti.math.vec2(u - lx / sc, v - ly / sc))
            col += ti.math.vec3(7.5, 4.2, 1.1) * ti.exp(-dl * dl * (420.0 * sc))
            col += ti.math.vec3(0.28, 0.13, 0.03) * ti.exp(-dl * dl * (38.0 * sc))

        # 5) Distant Pair of Blazing Crimson Car Brake Taillights near road vanishing point!
        for side in ti.static(range(2)):
            tx = -0.09 if side == 0 else 0.13
            dt = ti.math.length(ti.math.vec2(u - tx, v - 0.06))
            col += ti.math.vec3(8.5, 0.12, 0.08) * ti.exp(-dt * dt * 1600.0)
            col += ti.math.vec3(0.35, 0.015, 0.01) * ti.exp(-dt * dt * 85.0)

        # 6) Subtle turquoise shopfront sign on right street level
        s4 = ti.math.smoothstep(0.14, 0.10, ti.abs(u - 0.28)) * ti.math.smoothstep(0.07, 0.045, ti.abs(v - 0.16))
        col += ti.math.vec3(0.12, 2.2, 3.1) * s4

    return col


@ti.func
def fresnel_dielectric(cos_i: ti.f32, ior: ti.f32) -> ti.f32:
    ci = ti.math.clamp(cos_i, 0.0, 1.0)
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    return f0 + (1.0 - f0) * ti.pow(1.0 - ci, 5.0)


@ti.kernel
def render_wet_asphalt_kernel(
    img_hdr: ti.types.ndarray(dtype=ti.f32, ndim=3),
    width: ti.i32,
    height: ti.i32,
    cam_pos: ti.math.vec3,
    cam_target: ti.math.vec3,
    fov_deg: ti.f32,
    t_sec: ti.f32,
    mode: ti.i32,  # 0=Dry matte, 1=Uniform fake CG wet plastic, 2=Full Jensen(1999) + Ripples!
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

            col = ti.math.vec3(0.0, 0.0, 0.0)
            if rd.y < -0.002:
                # Intersect road plane y = 0
                t_hit = -cam_pos.y / rd.y
                if t_hit > 0.05 and t_hit < 85.0:
                    p = cam_pos + rd * t_hit
                    xz = ti.math.vec2(p.x, p.z)
                    ap = eval_asphalt_and_puddle(xz)
                    puddle_d = ap.x
                    agg_h = ap.y
                    stripe = ap.z

                    # Finite-difference micro-normal of porous asphalt gravel!
                    eps = 0.0045
                    hx = eval_asphalt_and_puddle(xz + ti.math.vec2(eps, 0.0)).y
                    hz = eval_asphalt_and_puddle(xz + ti.math.vec2(0.0, eps)).y
                    n_asph = ti.math.normalize(ti.math.vec3(-(hx - agg_h) * 3.8, 1.0, -(hz - agg_h) * 3.8))

                    # Base dry mineral tarmac albedo (warm grey-charcoal gravel + faded lane paint)
                    dry_alb = ti.math.vec3(0.16, 0.165, 0.175) * (0.72 + 0.58 * agg_h)
                    dry_alb = ti.math.mix(dry_alb, ti.math.vec3(0.72, 0.62, 0.24), stripe * 0.85)

                    # Soft ambient street neon irradiance illuminating diffuse tarmac
                    neon_diff = ti.math.vec3(0.09, 0.14, 0.22) * ti.math.smoothstep(3.5, -2.5, p.x) \
                              + ti.math.vec3(0.20, 0.06, 0.12) * ti.math.smoothstep(-3.5, 2.5, p.x) \
                              + ti.math.vec3(0.14, 0.09, 0.04) * ti.exp(-t_hit * 0.06)

                    if mode == 0:
                        # A. Dry Matte Asphalt Baseline (No wetness darkening, no puddles, broad mineral bounce!)
                        col = dry_alb * neon_diff * 1.45
                        r_d = ti.math.reflect(rd, n_asph)
                        col += sample_tokyo_night_env(r_d) * 0.035 * fresnel_dielectric(ti.math.dot(-rd, n_asph), 1.50)
                    elif mode == 1:
                        # B. Uniform Fake CG "Wet Plastic" Road (constant gloss everywhere, no porosity darkening or puddles!)
                        r_d = ti.math.reflect(rd, ti.math.normalize(ti.math.mix(n_asph, ti.math.vec3(0, 1, 0), 0.55)))
                        F = fresnel_dielectric(ti.math.dot(-rd, n_asph), 1.45)
                        col = dry_alb * neon_diff * 1.15 + sample_tokyo_night_env(r_d) * (0.12 + 0.45 * F)
                    else:
                        # C & D. EXACT JENSEN (1999) WET POROSITY DARKENING + MIRROR PUDDLES + INTERFERING RAINDROP RIPPLES!
                        # Continuous porosity wetness: damp shoulder transitions smoothly into flooded mirror puddle!
                        damp = ti.math.smoothstep(-0.24, -0.02, puddle_d)
                        puddle = ti.math.smoothstep(-0.012, 0.022, puddle_d)

                        # Jensen (1999) internal-reflection darkening: wet porous asphalt drops albedo by ~3.2x!
                        wet_alb = dry_alb * ti.math.mix(1.0, 0.26, damp)
                        # Puddle surface normal: flat mirror perturbed ONLY by expanding capillary raindrop ripples!
                        rip = eval_raindrop_ripples(xz, t_sec)
                        n_water = ti.math.normalize(ti.math.vec3(-rip.x, 1.0, -rip.y))
                        # Blend rough asphalt normal -> damp filled-pore normal -> mirror rippled puddle normal!
                        n_damp = ti.math.normalize(ti.math.mix(n_asph, ti.math.vec3(0.0, 1.0, 0.0), 0.48 * damp))
                        n_eff = ti.math.normalize(ti.math.mix(n_damp, n_water, puddle))

                        cos_v = ti.math.clamp(ti.math.dot(-rd, n_eff), 0.0, 1.0)
                        F_w = fresnel_dielectric(cos_v, 1.333)  # Exact air-water Fresnel (F0=0.02 -> 1.0 grazing!)

                        # Reflection: razor-sharp mirror in puddles, multi-sample blurred glossy sheen on damp asphalt!
                        r_dir = ti.math.reflect(rd, n_eff)
                        env_sharp = sample_tokyo_night_env(r_dir)
                        # Approximate rough damp tarmac blur with 3 jittered micro-lobe directions
                        env_rough = (
                            sample_tokyo_night_env(ti.math.normalize(r_dir + ti.math.vec3(0.06, 0.04, 0.0)))
                            + sample_tokyo_night_env(ti.math.normalize(r_dir + ti.math.vec3(-0.06, 0.05, 0.0)))
                            + sample_tokyo_night_env(ti.math.normalize(r_dir + ti.math.vec3(0.0, 0.09, 0.0)))
                        ) / 3.0
                        refl_col = ti.math.mix(env_rough * (0.35 + 0.55 * damp), env_sharp * 1.15, puddle)

                        # Subtle thin-film gasoline/oil rainbow slick along damp puddle rim!
                        oil_band = puddle * (1.0 - ti.math.smoothstep(0.01, 0.09, puddle_d)) * ti.math.smoothstep(0.45, 0.78, fbm4(xz * 2.4))
                        oil_ph = 6.283 * (fbm4(xz * 5.0) * 1.4 + cos_v * 0.8)
                        oil_tint = ti.math.vec3(0.5 + 0.5 * ti.cos(oil_ph), 0.5 + 0.5 * ti.cos(oil_ph + 2.1), 0.5 + 0.5 * ti.cos(oil_ph + 4.2))
                        refl_col = ti.math.mix(refl_col, refl_col * (0.65 + 1.15 * oil_tint), oil_band * 0.55)

                        # Energy-conserving combination: dark wet diffuse substrate + grazing Fresnel puddle reflection!
                        spec_w = ti.math.mix(F_w * (0.35 + 0.65 * damp), ti.math.clamp(F_w * 1.35 + 0.04, 0.04, 0.98), puddle)
                        col = wet_alb * neon_diff * (1.0 - spec_w * 0.85) + refl_col * spec_w

                    # Deep midnight rainy mist horizon
                    fog = 1.0 - ti.exp(-t_hit * 0.032)
                    mist_col = ti.math.vec3(0.008, 0.012, 0.022)
                    col = ti.math.mix(col, mist_col, fog)
                else:
                    col = sample_tokyo_night_env(rd)
            else:
                col = sample_tokyo_night_env(rd)

            # Falling backlit rain streaks in foreground air (visible in mode 2!)
            if mode == 2:
                rx = (u * 38.0 + v * 2.2)
                ry = (v * 6.5 + t_sec * 11.5)
                cid = ti.floor(ti.math.vec2(rx, ry))
                cf = ti.math.vec2(rx, ry) - cid
                rr = hash21(cid + ti.math.vec2(17.1, 3.7))
                if rr > 0.945:
                    streak = ti.math.smoothstep(0.07, 0.0, ti.abs(cf.x - 0.5)) * ti.math.smoothstep(0.5, 0.0, ti.abs(cf.y - 0.5))
                    col += ti.math.vec3(0.35, 0.42, 0.52) * streak * (rr - 0.945) * 14.0

            acc += col * inv_n

        img_hdr[py, px, 0] = acc.x
        img_hdr[py, px, 1] = acc.y
        img_hdr[py, px, 2] = acc.z


def bloom_and_agx(hdr: np.ndarray, exposure: float = 0.95) -> np.ndarray:
    """Anamorphic horizontal neon glare streak + multi-scale rain mist bloom + AgX filmic tone mapping!"""
    bright = np.maximum(hdr - 1.1, 0.0)
    b1 = gaussian_filter(bright, sigma=(4.0, 5.0, 0.0))
    b2 = gaussian_filter(bright, sigma=(14.0, 26.0, 0.0))  # Subtle cinema anamorphic horizontal neon flare!
    hdr_b = hdr + 0.18 * (0.55 * b1 + 0.45 * b2)

    val = np.maximum(hdr_b * exposure, 1e-6)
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
    y = np.clip(luma + (y - luma) * 1.16, 0.0, 1.0)
    srgb = np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(np.maximum(y, 0.0), 1.0 / 2.4) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main():
    t0 = time.time()
    W, H = 1920, 1200
    buf = np.zeros((H, W, 3), dtype=np.float32)

    cam_std = ti.math.vec3(0.05, 0.88, 4.2)
    tgt_std = ti.math.vec3(0.0, 0.36, -6.0)
    cam_low = ti.math.vec3(-0.35, 0.24, 3.6)
    tgt_low = ti.math.vec3(0.08, 0.14, -6.5)

    shots = [
        ("s15_v1_dry_asphalt.png",   cam_std, tgt_std, 48.0, 0, "A. Dry Matte Asphalt Baseline (No Porosity Darkening / No Puddles)"),
        ("s15_v1_fake_gloss.png",    cam_std, tgt_std, 48.0, 1, "B. Uniform Glossy CG Road (Fake Wet Plastic — Fails Porosity Physics)"),
        ("s15_v1_full_rain.png",     cam_std, tgt_std, 48.0, 2, "C. Full Jensen(1999) Wet Porosity + Mirror Puddles + Raindrop Ripples"),
        ("s15_v1_grazing_macro.png", cam_low, tgt_low, 44.0, 2, "D. 24cm Low-Angle Grazing Macro — Neon Fresnel Streaks & Capillary Rings"),
    ]

    imgs = []
    for fname, cp, ct, fov, mode, lbl in shots:
        ts = time.time()
        render_wet_asphalt_kernel(buf, W, H, cp, ct, fov, 2.35, mode, 3)
        ti.sync()
        rgb8 = bloom_and_agx(buf, exposure=0.88)
        Image.fromarray(rgb8).save(OUT_DIR / fname)
        imgs.append((rgb8, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (9, 10, 15))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #15 (cm-m Wetness) — Jensen(1999) Wet Asphalt, Neon Puddles & Rain Ripples (Taichi CUDA)", fill=(238, 240, 248), font=ft)

    for (arr, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(18, 20, 29))
        draw.text((x + 12, y + 12), lbl, fill=(224, 232, 246), font=fl)
        canvas.paste(Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(54, 62, 78), width=2)

    plate = OUT_DIR / "study15_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[OK] {plate}")

    # Render 120-frame 30fps (4s) 1280x720 Tokyo Rainy Night Neon Puddle MP4!
    ts = time.time()
    VW, VH = 1280, 720
    vbuf = np.zeros((VH, VW, 3), dtype=np.float32)
    mp4_path = OUT_DIR / "study15_neon_rain_asphalt.mp4"
    writer = imageio.get_writer(str(mp4_path), fps=30, codec="libx264", quality=8, macro_block_size=16)
    for f in range(120):
        t_sec = f / 30.0
        u = f / 120.0
        cp = ti.math.vec3(-0.32 + 0.55 * math.sin(u * math.pi), 0.34 + 0.16 * math.sin(u * math.pi), 4.1 - 1.2 * u)
        ct = ti.math.vec3(0.04, 0.24, -6.2)
        render_wet_asphalt_kernel(vbuf, VW, VH, cp, ct, 46.0, t_sec, 2, 2)
        ti.sync()
        writer.append_data(bloom_and_agx(vbuf, exposure=0.88))
    writer.close()
    print(f"[DONE] Study #15 MP4 (120f in {time.time()-ts:.2f}s) | Total: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
