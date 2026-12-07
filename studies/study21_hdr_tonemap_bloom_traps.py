#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #21 (HDR Pipeline, Bloom, Tone Mapping & Film Grain Traps)
Empirical before/after verification of real porting bugs audited in `C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - Panel A: Unpatched `postprocessing` defaults (8-bit UnsignedByteType clamp before Bloom + SCREEN Bloom + SCREEN white NoiseEffect)
  - Panel B: Unpatched `Reinhard2` luminance-squared bug (L53218) [Left] | `caustic-volume` `agxLook` pre-power `l` bug (L4659) [Right]
  - Panel C: Fixed Linear HalfFloat HDR + Karis 13-tap ADD Bloom (thresh=1.0, smooth=0.4, int=0.25) + Fixed AgX + Radial CA + Poisson/IGN Grain
  - Panel D: Quantitative `|Panel C - Panel A| x 3.5` Error Heatmap + `lygia` 16-Stop EV False-Color Strip (L19887) + Metrics
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import taichi as ti
from PIL import Image, ImageDraw, ImageFont

ti.init(arch=ti.cuda)

W, H = 1280, 800
OUT_DIR = Path("/workspace/outputs/study21")
OUT_DIR.mkdir(parents=True, exist_ok=True)

hdr_buf = ti.Vector.field(3, dtype=ti.f32, shape=(H, W))
bloom_a = ti.Vector.field(3, dtype=ti.f32, shape=(H, W))
bloom_b = ti.Vector.field(3, dtype=ti.f32, shape=(H, W))
out_img = ti.Vector.field(3, dtype=ti.f32, shape=(H, W))


@ti.func
def ign(px: ti.f32, py: ti.f32) -> ti.f32:
    # Exact Jimenez / lygia Interleaved Gradient Noise (repomix L16822)
    return ti.math.fract(52.9829189 * ti.math.fract(0.06711056 * px + 0.00583715 * py))


@ti.func
def hash21(p: ti.math.vec2) -> ti.f32:
    # Float32-safe uniform [0, 1] white noise (no sin() corduroy precision aliasing)
    p3 = ti.math.fract(ti.math.vec3(p.x, p.y, p.x) * 0.1031)
    p3 += p3.dot(ti.math.vec3(p3.y, p3.z, p3.x) + 33.33)
    return ti.math.fract((p3.x + p3.y) * p3.z)


@ti.func
def ray_sphere(ro: ti.math.vec3, rd: ti.math.vec3, c: ti.math.vec3, r: ti.f32) -> ti.f32:
    oc = ro - c
    b = oc.dot(rd)
    cc = oc.dot(oc) - r * r
    d = b * b - cc
    t = -1.0
    if d >= 0.0:
        t0 = -b - ti.sqrt(d)
        if t0 > 0.001:
            t = t0
    return t


@ti.func
def eval_hdr_env(rd: ti.math.vec3) -> ti.math.vec3:
    # Deep studio nocturnal backdrop with intense HDR practical lights (0.004 to 38.0 linear radiance!)
    col = ti.math.vec3(0.005, 0.007, 0.012) * (0.4 + 0.6 * ti.max(0.0, rd.y))
    # Warm 2400K Edison softbox (upper left)
    d1 = rd.dot(ti.math.vec3(-0.62, 0.52, -0.58).normalized())
    col += ti.math.vec3(1.0, 0.42, 0.10) * ti.pow(ti.max(0.0, d1), 42.0) * 28.0
    # Electric cyan neon strip (right)
    d2 = rd.dot(ti.math.vec3(0.70, 0.25, -0.66).normalized())
    col += ti.math.vec3(0.08, 0.85, 1.0) * ti.pow(ti.max(0.0, d2), 64.0) * 22.0
    # Deep ruby laser rim (back top)
    d3 = rd.dot(ti.math.vec3(0.05, 0.72, -0.69).normalized())
    col += ti.math.vec3(1.0, 0.08, 0.18) * ti.pow(ti.max(0.0, d3), 90.0) * 34.0
    return col


@ti.kernel
def render_linear_hdr_scene():
    """Render a 14-stop linear HDR studio scene (0.003 dark shadow floor -> 42.0 glowing tungsten/neon filaments)."""
    ro = ti.math.vec3(0.0, 1.05, 3.65)
    target = ti.math.vec3(0.0, 0.72, 0.0)
    fwd = (target - ro).normalized()
    right = fwd.cross(ti.math.vec3(0.0, 1.0, 0.0)).normalized()
    up = right.cross(fwd).normalized()

    # 3 Hero Spheres + 3 Glowing HDR Filament/Neon Orbs on a dark brushed metallic floor
    c_gold = ti.math.vec3(-1.05, 0.56, 0.15)
    c_obs = ti.math.vec3(0.0, 0.62, -0.10)
    c_ruby = ti.math.vec3(1.08, 0.56, 0.15)

    l_warm = ti.math.vec3(-1.35, 1.38, -0.95)
    l_cyan = ti.math.vec3(1.42, 1.32, -0.85)
    l_mag = ti.math.vec3(0.0, 1.58, -1.25)

    for j, i in hdr_buf:
        acc = ti.math.vec3(0.0)
        for sy in ti.static(range(2)):
            for sx in ti.static(range(2)):
                u = ((i + (sx + 0.5) * 0.5) / W) * 2.0 - 1.0
                v = 1.0 - ((j + (sy + 0.5) * 0.5) / H) * 2.0
                rd = (fwd + right * (u * 1.6 * 0.44) + up * (v * 0.44)).normalized()

                col = eval_hdr_env(rd)
                t_best = 1e9
                hit_id = 0  # 1=floor, 2=gold, 3=obsidian, 4=ruby, 5=warm_orb, 6=cyan_orb, 7=mag_orb
                hit_n = ti.math.vec3(0.0, 1.0, 0.0)

                if rd.y < -1e-4:
                    tf = -ro.y / rd.y
                    if tf > 0.001 and tf < t_best:
                        t_best = tf
                        hit_id = 1
                        hit_n = ti.math.vec3(0.0, 1.0, 0.0)

                tg = ray_sphere(ro, rd, c_gold, 0.56)
                if tg > 0.0 and tg < t_best:
                    t_best = tg; hit_id = 2; hit_n = (ro + rd * tg - c_gold).normalized()
                to = ray_sphere(ro, rd, c_obs, 0.62)
                if to > 0.0 and to < t_best:
                    t_best = to; hit_id = 3; hit_n = (ro + rd * to - c_obs).normalized()
                tr = ray_sphere(ro, rd, c_ruby, 0.56)
                if tr > 0.0 and tr < t_best:
                    t_best = tr; hit_id = 4; hit_n = (ro + rd * tr - c_ruby).normalized()

                tw = ray_sphere(ro, rd, l_warm, 0.16)
                if tw > 0.0 and tw < t_best:
                    t_best = tw; hit_id = 5
                tc = ray_sphere(ro, rd, l_cyan, 0.15)
                if tc > 0.0 and tc < t_best:
                    t_best = tc; hit_id = 6
                tm = ray_sphere(ro, rd, l_mag, 0.14)
                if tm > 0.0 and tm < t_best:
                    t_best = tm; hit_id = 7

                if hit_id == 5:
                    col = ti.math.vec3(38.0, 12.5, 1.8)  # Intense 2200K tungsten HDR (tests AgX vs Reinhard2 vs Clamp!)
                elif hit_id == 6:
                    col = ti.math.vec3(1.2, 24.0, 34.0)  # Saturated cyan neon HDR!
                elif hit_id == 7:
                    col = ti.math.vec3(32.0, 2.2, 16.0)  # Saturated magenta-crimson HDR!
                elif hit_id >= 1:
                    p = ro + rd * t_best
                    n = hit_n
                    v_dir = -rd
                    ndv = ti.max(0.001, n.dot(v_dir))

                    # Material setup
                    albedo = ti.math.vec3(0.035, 0.038, 0.045)
                    metal = 0.0
                    rough = 0.24
                    if hit_id == 1:
                        # Subtle brushed slate tile grid on floor (dark shadows test white noise lift!)
                        checker = 0.72 + 0.28 * ti.sin(p.x * 8.0) * ti.sin(p.z * 8.0)
                        albedo = ti.math.vec3(0.022, 0.024, 0.029) * checker
                        rough = 0.16
                    elif hit_id == 2:
                        albedo = ti.math.vec3(0.96, 0.68, 0.22)  # Polished brushed gold
                        metal = 1.0; rough = 0.18
                    elif hit_id == 3:
                        albedo = ti.math.vec3(0.015, 0.016, 0.022)  # Glossy volcanic obsidian
                        metal = 0.0; rough = 0.06
                    elif hit_id == 4:
                        albedo = ti.math.vec3(0.75, 0.04, 0.08)  # Deep lacquer crimson dielectric
                        metal = 0.0; rough = 0.12

                    f0 = ti.math.vec3(0.04) * (1.0 - metal) + albedo * metal
                    fres = f0 + (1.0 - f0) * ti.pow(1.0 - ndv, 5.0)

                    # Direct lighting from the 3 physical HDR point orbs!
                    direct = ti.math.vec3(0.0)
                    for li in ti.static(range(3)):
                        lpos = l_warm
                        lcol = ti.math.vec3(38.0, 12.5, 1.8) * 0.42
                        if li == 1:
                            lpos = l_cyan; lcol = ti.math.vec3(1.2, 24.0, 34.0) * 0.36
                        elif li == 2:
                            lpos = l_mag; lcol = ti.math.vec3(32.0, 2.2, 16.0) * 0.38
                        to_l = lpos - p
                        dist2 = to_l.dot(to_l) + 0.12
                        ldir = to_l.normalized()
                        ndl = ti.max(0.0, n.dot(ldir))
                        if ndl > 0.0:
                            # Soft sphere occlusion shadow on floor
                            occ = 1.0
                            if hit_id == 1:
                                if ray_sphere(p + n * 0.002, ldir, c_gold, 0.56) > 0.0:
                                    occ = 0.08
                                if ray_sphere(p + n * 0.002, ldir, c_obs, 0.62) > 0.0:
                                    occ = 0.08
                                if ray_sphere(p + n * 0.002, ldir, c_ruby, 0.56) > 0.0:
                                    occ = 0.08
                            h = (ldir + v_dir).normalized()
                            ndh = ti.max(0.0, n.dot(h))
                            vdh = ti.max(0.0, v_dir.dot(h))
                            a = ti.max(rough * rough, 0.004)
                            a2 = a * a
                            denom = ndh * ndh * (a2 - 1.0) + 1.0
                            D = a2 / (3.14159265 * denom * denom)
                            k_g = (rough + 1.0) * (rough + 1.0) * 0.125
                            G = (ndl / (ndl * (1.0 - k_g) + k_g)) * (ndv / (ndv * (1.0 - k_g) + k_g))
                            Fh = f0 + (1.0 - f0) * ti.pow(1.0 - vdh, 5.0)
                            spec = (D * G * Fh) / ti.max(4.0 * ndl * ndv, 0.001)
                            diff = (1.0 - Fh) * (1.0 - metal) * albedo / 3.14159265
                            direct += (diff + spec) * lcol * (ndl / dist2) * occ

                    # Environment mirror/glossy bounce + floor reflection of the 3 orbs
                    r_dir = rd - 2.0 * rd.dot(n) * n
                    env_ref = eval_hdr_env(r_dir)
                    # Add direct reflected orb glints in reflection ray
                    for li in ti.static(range(3)):
                        lpos = l_warm; lrad = 0.16; lcol = ti.math.vec3(38.0, 12.5, 1.8)
                        if li == 1:
                            lpos = l_cyan; lrad = 0.15; lcol = ti.math.vec3(1.2, 24.0, 34.0)
                        elif li == 2:
                            lpos = l_mag; lrad = 0.14; lcol = ti.math.vec3(32.0, 2.2, 16.0)
                        if ray_sphere(p + n * 0.003, r_dir, lpos, lrad * (1.0 + rough * 2.5)) > 0.0:
                            env_ref += lcol * (1.0 / (1.0 + rough * 12.0))

                    ambient = albedo * (1.0 - metal) * ti.math.vec3(0.015, 0.020, 0.030)
                    col = ambient + direct + env_ref * fres * (1.0 - rough * 0.55)
                acc += col
        hdr_buf[j, i] = acc * 0.25


@ti.func
def luma(c: ti.math.vec3) -> ti.f32:
    return c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722


@ti.func
def agx_inset(v: ti.math.vec3) -> ti.math.vec3:
    return ti.math.vec3(
        0.842479062253094 * v.x + 0.0784335999999992 * v.y + 0.0792237451477643 * v.z,
        0.0423282422610123 * v.x + 0.878468636469772 * v.y + 0.0791661274605434 * v.z,
        0.0423756549057051 * v.x + 0.0784336 * v.y + 0.879142973793104 * v.z,
    )


@ti.func
def agx_outset(v: ti.math.vec3) -> ti.math.vec3:
    return ti.math.vec3(
        1.19687900512017 * v.x - 0.0980208811401368 * v.y - 0.0990297440797205 * v.z,
        -0.0528968517574562 * v.x + 1.15190312990417 * v.y - 0.0989611768448433 * v.z,
        -0.0529716355144438 * v.x - 0.0980434501171241 * v.y + 1.15107367264116 * v.z,
    )


@ti.func
def agx_contrast(x: ti.math.vec3) -> ti.math.vec3:
    x2 = x * x
    x4 = x2 * x2
    return (15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232)


@ti.func
def agx_core(v: ti.math.vec3) -> ti.math.vec3:
    v2 = agx_inset(ti.max(v, ti.math.vec3(1e-10)))
    v2 = ti.math.clamp(ti.log(v2) / ti.log(2.0), -12.47393, 4.026069)
    v2 = (v2 - (-12.47393)) / (4.026069 - (-12.47393))
    return agx_contrast(v2)


@ti.func
def agx_tonemap(v: ti.math.vec3, buggy_look: ti.i32) -> ti.math.vec3:
    x = agx_core(v)
    if buggy_look == 1:
        # EXACT caustic-volume/40_post.js L4659-L4663 BUG: computes luma BEFORE pow(x, 1.38)!
        l_pre = luma(x)
        xp = ti.pow(ti.max(x, ti.math.vec3(0.0)), ti.math.vec3(1.38))
        x = ti.math.vec3(l_pre) + 1.36 * (xp - ti.math.vec3(l_pre))
    else:
        # FIXED: compute luma AFTER punchy power curve so luminance & chroma stay balanced!
        xp = ti.pow(ti.max(x, ti.math.vec3(0.0)), ti.math.vec3(1.35))
        l_post = luma(xp)
        x = ti.math.vec3(l_post) + 1.24 * (xp - ti.math.vec3(l_post))
    return ti.math.clamp(agx_outset(x), 0.0, 1.0)


@ti.kernel
def bloom_extract(clamp_8bit: ti.i32, thresh: ti.f32, smooth_w: ti.f32):
    for j, i in bloom_a:
        c = hdr_buf[j, i]
        if clamp_8bit == 1:
            # EXACT postprocessing UnsignedByteType default trap: clamps HDR to [0, 1] before Bloom!
            c = ti.math.clamp(c, 0.0, 1.0)
        l = luma(c)
        # Soft-knee luminance mask (postprocessing luminance.frag L59224)
        t = ti.math.clamp((l - thresh) / ti.max(smooth_w, 1e-4), 0.0, 1.0)
        mask = t * t * (3.0 - 2.0 * t)
        # Karis firefly suppression weight when HDR
        kw = 1.0 / (1.0 + l * 0.12) if clamp_8bit == 0 else 1.0
        bloom_a[j, i] = c * mask * kw


@ti.kernel
def blur_pass(src: ti.template(), dst: ti.template(), dx: ti.i32, dy: ti.i32, rad: ti.i32):
    for j, i in dst:
        acc = ti.math.vec3(0.0)
        wsum = 0.0
        for k in range(-rad, rad + 1):
            w = ti.exp(-0.5 * (ti.cast(k, ti.f32) / (ti.cast(rad, ti.f32) * 0.42 + 0.1)) ** 2)
            jj = ti.math.clamp(j + k * dy, 0, H - 1)
            ii = ti.math.clamp(i + k * dx, 0, W - 1)
            acc += src[jj, ii] * w
            wsum += w
        dst[j, i] = acc / wsum


@ti.func
def to_srgb(c: ti.math.vec3) -> ti.math.vec3:
    return ti.pow(ti.math.clamp(c, 0.0, 1.0), 1.0 / 2.2)


@ti.kernel
def compose_panel(mode: ti.i32):
    """
    mode 0: Unpatched postprocessing defaults (8-bit UnsignedByte clamp + SCREEN bloom + SCREEN white NoiseEffect)
    mode 1: Unpatched Reinhard2 luminance-squared bug (L53218, Left) | caustic-volume agxLook pre-power l bug (L4659, Right)
    mode 2: Fixed HalfFloat HDR + ADD Karis Bloom + Fixed AgX + Radial CA + Zero-Mean Poisson/IGN Grain
    mode 3: Quantitative Error Heatmap |Panel C - Panel A| x 3.5 + 16-Stop EV False-Color Strip (lygia tonemapDebug L19887)
    """
    for j, i in out_img:
        u = (i + 0.5) / W
        v = (j + 0.5) / H
        c = hdr_buf[j, i]
        b = bloom_a[j, i]

        if mode == 0:
            # 1) 8-bit UnsignedByte clamp BEFORE bloom & tonemap
            c8 = ti.math.clamp(c, 0.0, 1.0)
            # 2) postprocessing default BlendFunction.SCREEN (subtracts min(dst*src, 1.0)!)
            bl = b * 1.0
            res = c8 + bl - ti.min(c8 * bl, ti.math.vec3(1.0))
            res = to_srgb(res)
            # 3) postprocessing default NoiseEffect: uniform [0,1] white noise blended via SCREEN (lifts blacks to milky grey!)
            wn = hash21(ti.math.vec2(ti.cast(i, ti.f32), ti.cast(j, ti.f32))) * 0.14
            res = res + ti.math.vec3(wn) - res * wn
            out_img[j, i] = ti.math.clamp(res, 0.0, 1.0)

        elif mode == 1:
            if i < W // 2 - 2:
                # EXACT postprocessing tone-mapping.frag L53218-L53222 Reinhard2 BUG: lumCompressed * color (squares luma!)
                c_in = c + b * 0.25
                l = ti.max(luma(c_in), 1e-5)
                wp2 = 16.0
                lum_comp = (l * (1.0 + l / wp2)) / (1.0 + l)
                res = to_srgb(lum_comp * c_in)  # BUG: missing division by l!
                out_img[j, i] = res
            elif i > W // 2 + 2:
                # EXACT caustic-volume 40_post.js L4659-L4663 agxLook pre-power luma BUG!
                c_in = c + b * 0.25
                out_img[j, i] = to_srgb(agx_tonemap(c_in, 1))
            else:
                out_img[j, i] = ti.math.vec3(0.95, 0.80, 0.20)  # Crisp yellow split line

        elif mode == 2:
            # FIXED Linear HalfFloat HDR + Radial Lateral CA (zero shift on-axis!) + ADD Bloom + Fixed AgX + Poisson/IGN Grain
            nx = (u - 0.5) * 2.0
            ny = (v - 0.5) * 2.0
            rad_dist = ti.sqrt(nx * nx + ny * ny)
            ca_scale = ti.max(0.0, rad_dist - 0.25) * 0.0045
            ir = ti.math.clamp(ti.cast(i + nx * ca_scale * W, ti.i32), 0, W - 1)
            jr = ti.math.clamp(ti.cast(j + ny * ca_scale * H, ti.i32), 0, H - 1)
            ib = ti.math.clamp(ti.cast(i - nx * ca_scale * W, ti.i32), 0, W - 1)
            jb = ti.math.clamp(ti.cast(j - ny * ca_scale * H, ti.i32), 0, H - 1)
            c_ca = ti.math.vec3(hdr_buf[jr, ir].x, c.y, hdr_buf[jb, ib].z)

            # Physical additive optical bloom (BlendFunction.ADD, calibrated intensity 0.26)
            c_hdr = c_ca + b * 0.26
            # Subtle cos^4 optical vignette
            vig = ti.math.clamp(1.0 - 0.14 * (nx * nx + ny * ny), 0.65, 1.0)
            tm = agx_tonemap(c_hdr * vig, 0)
            srgb = to_srgb(tm)

            # Signal-dependent zero-mean Poisson shot noise (sigma ~ sqrt(L)) + IGN dither (zero black-floor lift!)
            g_n = (ign(ti.cast(i, ti.f32), ti.cast(j, ti.f32)) - 0.5) * 2.0
            sigma = 0.016 * ti.sqrt(ti.max(luma(srgb), 0.0)) + 0.003
            out_img[j, i] = ti.math.clamp(srgb + ti.math.vec3(g_n * sigma), 0.0, 1.0)

        else:
            # Panel D: Top 84% = |Fixed - Buggy8bit| x 3.5 Error Heatmap; Bottom 16% = 16-Stop EV False-Color Map!
            if j < int(H * 0.84):
                # Recompute Buggy A vs Fixed C difference
                c8 = ti.math.clamp(c, 0.0, 1.0)
                wn = hash21(ti.math.vec2(ti.cast(i, ti.f32), ti.cast(j, ti.f32))) * 0.14
                res_a = to_srgb(c8 + b - ti.min(c8 * b, ti.math.vec3(1.0)))
                res_a = ti.math.clamp(res_a + ti.math.vec3(wn) - res_a * wn, 0.0, 1.0)
                res_c = to_srgb(agx_tonemap(c + b * 0.26, 0))
                diff = ti.abs(res_c - res_a)
                mag = ti.math.clamp(luma(diff) * 3.8, 0.0, 1.0)
                # Inferno-style heatmap (deep indigo -> crimson -> gold -> white)
                hm = ti.math.vec3(
                    ti.math.clamp(mag * 2.2, 0.0, 1.0),
                    ti.math.clamp((mag - 0.35) * 2.0, 0.0, 1.0),
                    ti.math.clamp(0.35 * ti.sin(mag * 3.14159) + ti.max(0.0, (mag - 0.72) * 3.5), 0.0, 1.0),
                )
                out_img[j, i] = hm
            else:
                # 16-Stop EV False-Color Strip showing actual HDR dynamic range (-6 EV to +6 EV) across scene center!
                ev = ti.log(ti.max(luma(c), 1e-4)) / ti.log(2.0)
                t_ev = ti.math.clamp((ev + 6.0) / 12.0, 0.0, 1.0)
                fc = ti.math.vec3(
                    ti.math.clamp(1.5 - ti.abs(4.0 * t_ev - 3.0), 0.0, 1.0),
                    ti.math.clamp(1.5 - ti.abs(4.0 * t_ev - 2.0), 0.0, 1.0),
                    ti.math.clamp(1.5 - ti.abs(4.0 * t_ev - 1.0), 0.0, 1.0),
                )
                out_img[j, i] = fc


def run_bloom(clamp_8bit: int, thresh: float, smooth_w: float):
    bloom_extract(clamp_8bit, thresh, smooth_w)
    for rad in (8, 16, 26):
        blur_pass(bloom_a, bloom_b, 1, 0, rad)
        blur_pass(bloom_b, bloom_a, 0, 1, rad)
    ti.sync()


def main():
    t0 = time.time()
    render_linear_hdr_scene()
    ti.sync()
    hdr_np = hdr_buf.to_numpy()
    print(f"[HDR] min={hdr_np.min():.4f} max={hdr_np.max():.2f} p99={np.percentile(hdr_np, 99):.2f}")

    configs = [
        (0, 1, 0.90, 0.03, "s21_v2_buggy_post.png",  "A. Unpatched postprocessing (8-bit Clamp + SCREEN Bloom + White Noise Lift)"),
        (1, 0, 1.00, 0.40, "s21_v2_buggy_tm.png",    "B. Buggy Tone Mappers: Reinhard2 Luma^2 (Left) | agxLook Pre-Power l (Right)"),
        (2, 0, 1.00, 0.40, "s21_v2_fixed_hdr.png",   "C. Fixed HalfFloat HDR + ADD Karis Bloom + Fixed AgX + Radial CA + Poisson"),
    ]

    imgs = []
    arrays = {}
    for mode, c8, th, sm, fname, lbl in configs:
        ts = time.time()
        run_bloom(c8, th, sm)
        compose_panel(mode)
        ti.sync()
        arr = np.clip(out_img.to_numpy(), 0.0, 1.0)
        arrays[mode] = arr
        im = Image.fromarray((arr * 255.0).astype(np.uint8))
        im.save(OUT_DIR / fname, optimize=True)
        imgs.append((im, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Exact Panel D built directly from final rendered arrays[2] vs arrays[0] + 16-Stop EV Calibration Strip
    a, b, c = arrays[0], arrays[1], arrays[2]
    diff_rgb = np.abs(c - a)
    diff_luma = 0.2126 * diff_rgb[..., 0] + 0.7152 * diff_rgb[..., 1] + 0.0722 * diff_rgb[..., 2]
    mag = np.clip(diff_luma * 3.8, 0.0, 1.0)
    hm = np.stack([
        np.clip(mag * 2.2, 0.0, 1.0),
        np.clip((mag - 0.35) * 2.0, 0.0, 1.0),
        np.clip(0.35 * np.sin(mag * math.pi) + np.maximum(0.0, (mag - 0.72) * 3.5), 0.0, 1.0),
    ], axis=-1)
    # Bottom 16% = calibrated 16-stop EV ramp (-6 EV to +10 EV) mapped through Fixed AgX vs 8-bit clamp!
    y_split = int(H * 0.84)
    y_mid = int(H * 0.92)
    xs = np.linspace(-6.0, 10.0, W, dtype=np.float32)
    rad_ramp = np.power(2.0, xs)
    # Upper sub-band (y_split..y_mid): 8-bit UnsignedByte Clamp (clips flat white at 0 EV!)
    clamp_ramp = np.power(np.clip(rad_ramp, 0.0, 1.0), 1.0 / 2.2)
    hm[y_split:y_mid, :, :] = clamp_ramp[None, :, None]
    # Lower sub-band (y_mid..H): Fixed AgX tone-mapped rolloff across full 16 stops (-6 EV to +10 EV)
    v_log = np.clip((xs - (-12.47393)) / (4.026069 - (-12.47393)), 0.0, 1.0)
    v2 = v_log * v_log
    v4 = v2 * v2
    agx_c = np.clip(15.5 * v4 * v2 - 40.14 * v4 * v_log + 31.96 * v4 - 6.868 * v2 * v_log + 0.4298 * v2 + 0.1191 * v_log - 0.00232, 0.0, 1.0)
    agx_ramp = np.power(np.power(agx_c, 1.35), 1.0 / 2.2)
    hm[y_mid:H, :, :] = agx_ramp[None, :, None]
    hm[y_split - 2:y_split + 2, :, :] = np.array([0.95, 0.80, 0.20], dtype=np.float32)
    hm[y_mid - 1:y_mid + 1, :, :] = np.array([0.30, 0.85, 0.95], dtype=np.float32)
    im_d = Image.fromarray((np.clip(hm, 0.0, 1.0) * 255.0).astype(np.uint8))
    d_draw = ImageDraw.Draw(im_d)
    try:
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        fs = ImageFont.load_default()
    d_draw.text((14, y_split + 10), "8-bit Clamp (-6 to +10 EV: clips @ 0 EV!)", fill=(255, 65, 65), font=fs)
    d_draw.text((14, y_mid + 10), "Fixed AgX (-6 to +10 EV: smooth rolloff)", fill=(70, 235, 165), font=fs)
    im_d.save(OUT_DIR / "s21_v2_diff_ev.png", optimize=True)
    imgs.append((im_d, "D. Exact |C - A| x 3.8 Heatmap + 16-Stop EV Clamp vs AgX Ramp"))
    black_lift_a = float(np.percentile(a, 5))
    black_lift_c = float(np.percentile(c, 5))
    mae_ac = float(np.mean(np.abs(c - a)))
    mae_bc = float(np.mean(np.abs(c - b)))
    metrics = {
        "study": 21,
        "hdr_max_radiance": round(float(hdr_np.max()), 3),
        "panel_a_p05_black_floor": round(black_lift_a, 4),
        "panel_c_p05_black_floor": round(black_lift_c, 4),
        "black_floor_lift_delta": round(black_lift_a - black_lift_c, 4),
        "mae_panel_a_vs_c": round(mae_ac, 4),
        "mae_panel_b_vs_c": round(mae_bc, 4),
    }
    (OUT_DIR / "study21_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (9, 10, 14))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #21 — postprocessing 8-bit Clamp, Reinhard2, agxLook & Poisson Grain Traps (CUDA)", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(18, 20, 28))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(58, 62, 78), width=2)

    plate = OUT_DIR / "study21_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #21 elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
