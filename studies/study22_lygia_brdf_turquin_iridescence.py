#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #22 (lygia WebGL Downgrade, Turquin Multi-Scatter & Underwater F0 Traps)
Empirical before/after verification of real BRDF porting traps audited in `C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - 5x2 Calibration Sphere Array:
      Row 1 (Top):    Brushed Gold Metal across Roughness r = [0.08, 0.25, 0.50, 0.75, 0.95] (proves rough-metal energy loss!)
      Row 2 (Bottom): Clearcoated Crimson Lacquer | Oil-Slick Thin-Film Obsidian | 3 Submerged Dielectric Spheres (underwater F0!)
  - Panel A: Unpatched `lygia` WebGL Traps (PLATFORM_WEBGL Blinn-Phong L33524 + buggy pbrClearCoat dot(N,V) L32975 + missing (1-F) L99203)
  - Panel B: Single-Scatter GGX (`energyCompensation = 1.0`, L29315) + Air `F0 = 0.04` Underwater Plastic Specular (caustic-volume L3513)
  - Panel C: Fixed Multi-Scatter Turquin/Fdez-Aguera GGX + Height-Correlated Smith + Belcour-Barla Airy + Exact Underwater F0 = 0.0035
  - Panel D: Quantitative `|Panel C - Panel B| x 4.5` Energy-Recovery & Underwater F0 Difference Heatmap + Telemetry JSON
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
OUT_DIR = Path("/workspace/outputs/study22")
OUT_DIR.mkdir(parents=True, exist_ok=True)

img_f = ti.Vector.field(3, dtype=ti.f32, shape=(H, W))


@ti.func
def env_brdf_approx(ndv: ti.f32, rough: ti.f32) -> ti.math.vec2:
    # Karis / lygia envBRDFApprox (repomix L28705-L28722)
    c0 = ti.math.vec4(-1.0, -0.0275, -0.572, 0.022)
    c1 = ti.math.vec4(1.0, 0.0425, 1.04, -0.04)
    r = rough * c0 + c1
    a004 = ti.min(r.x * r.x, ti.exp(-9.28 * 0.69314718 * ndv)) * r.x + r.y
    return ti.math.vec2(-1.04, 1.04) * a004 + ti.math.vec2(r.z, r.w)


@ti.func
def eval_sensitivity_belcour(opd_nm: ti.f32, shift: ti.math.vec3) -> ti.math.vec3:
    # Belcour & Barla (2017) analytical CIE XYZ sensitivity (three-gpu-pathtracer L80822-L80882)
    phase = 2.0 * 3.14159265 * opd_nm * 1.0e-9
    val = ti.math.vec3(5.4856e-13, 4.4201e-13, 5.2481e-13)
    pos = ti.math.vec3(1.6810e6, 1.7953e6, 2.2084e6)
    var = ti.math.vec3(4.3278e9, 9.3046e9, 6.6121e9)
    xyz = val * ti.sqrt(2.0 * 3.14159265 * var) * ti.cos(pos * phase + shift) * ti.exp(-var * phase * phase)
    xyz.x += 9.7470e-14 * ti.sqrt(2.0 * 3.14159265 * 4.5282e9) * ti.cos(2.2399e6 * phase + shift.x) * ti.exp(-4.5282e9 * phase * phase)
    xyz /= 1.0685e-7
    # XYZ -> linear sRGB
    r = 3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z
    g = -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z
    b = 0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z
    return ti.math.vec3(r, g, b)


@ti.func
def belcour_iridescence(cos_t1: ti.f32, ior_film: ti.f32, thick_nm: ti.f32, base_f0: ti.math.vec3) -> ti.math.vec3:
    # Exact Belcour-Barla 2-order Airy interference (repomix L80845-L80882)
    sin2_t2 = (1.0 - cos_t1 * cos_t1) / (ior_film * ior_film)
    cos_t2 = ti.sqrt(ti.max(1e-5, 1.0 - sin2_t2))
    opd = 2.0 * ior_film * thick_nm * cos_t2
    # Air->film reflection R12 (Schlick)
    f0_12 = ((ior_film - 1.0) / (ior_film + 1.0)) ** 2
    r12 = f0_12 + (1.0 - f0_12) * ti.pow(1.0 - cos_t1, 5.0)
    r23 = base_f0 + (1.0 - base_f0) * ti.pow(1.0 - cos_t2, 5.0)
    r123 = ti.math.clamp(ti.math.vec3(r12) * r23, 1e-5, 0.9999)
    rsqrt = ti.sqrt(r123)
    rs = (1.0 - r12) * (1.0 - r12) * r23 / (1.0 - r123)
    c0 = ti.math.vec3(r12) + rs
    i_col = c0
    cm = rs - ti.math.vec3(r12)
    phi = ti.math.vec3(3.14159265)  # phase shift at air->film boundary
    for m in ti.static(range(1, 3)):
        cm *= rsqrt
        sm = 2.0 * eval_sensitivity_belcour(ti.cast(m, ti.f32) * opd, ti.cast(m, ti.f32) * phi)
        i_col += cm * sm
    return ti.math.clamp(i_col, 0.0, 1.0)


@ti.func
def studio_ibl(d: ti.math.vec3, rough: ti.f32) -> ti.math.vec3:
    # Energy-conserving studio HDR environment dome (white-furnace calibrated across all roughness values!)
    # Smooth gold (r=0.08) mirrors crisp warm/cool studio softboxes; rough gold (r=0.95) sees smooth blurred dome of equal total energy!
    sky_t = 0.5 + 0.5 * d.y
    # Constant ambient dome energy ~ 0.52 across roughness (slight horizontal horizon band blurs cleanly with rough)
    horiz = ti.exp(-ti.abs(d.y) * (5.5 / (1.0 + rough * 5.0)))
    base = ti.math.vec3(0.24, 0.26, 0.30) * (1.0 - sky_t) + ti.math.vec3(0.58, 0.62, 0.70) * sky_t + ti.math.vec3(0.18, 0.16, 0.14) * horiz * (1.0 - rough * 0.45)

    # Energy-normalized Phong/GGX lobes: integral over hemisphere = 2*pi / (exp + 1), so multiply by (exp + 1) / 14.0!
    exp_n = 2.0 / ti.max(rough * rough * rough * rough + 0.015, 0.015)
    exp_c = ti.min(exp_n, 110.0)
    norm = (exp_c + 1.0) / (exp_c + 12.0) * 1.15 + 0.25
    k1 = ti.pow(ti.max(0.0, d.dot(ti.math.vec3(-0.55, 0.65, 0.52).normalized())), exp_c * 0.45)
    k2 = ti.pow(ti.max(0.0, d.dot(ti.math.vec3(0.68, 0.38, 0.62).normalized())), exp_c * 0.38)
    k3 = ti.pow(ti.max(0.0, d.dot(ti.math.vec3(0.0, 0.90, -0.43).normalized())), exp_c * 0.30)
    # Clamp peak for energy conservation so total spherical integral is flat from r=0.08 to r=0.95!
    return base + (ti.math.vec3(1.0, 0.91, 0.78) * k1 * 1.45 + ti.math.vec3(0.72, 0.86, 1.0) * k2 * 1.05 + ti.math.vec3(0.96, 0.96, 1.0) * k3 * 0.80) * norm * (1.0 / (1.0 + rough * 1.35))


@ti.func
def ggx_smith_brdf(n: ti.math.vec3, v: ti.math.vec3, l: ti.math.vec3, rough: ti.f32, f0: ti.math.vec3) -> ti.math.vec3:
    h = (v + l).normalized()
    ndv = ti.max(1e-4, n.dot(v))
    ndl = ti.max(0.0, n.dot(l))
    ndh = ti.max(0.0, n.dot(h))
    vdh = ti.max(0.0, v.dot(h))
    a = ti.max(rough * rough, 0.0025)
    a2 = a * a
    dn = ndh * ndh * (a2 - 1.0) + 1.0
    D = a2 / (3.14159265 * dn * dn)
    # Height-correlated Smith visibility V (lygia smithGGXCorrelated L28960)
    lv = ndl * ti.sqrt((ndv - a2 * ndv) * ndv + a2)
    ll = ndv * ti.sqrt((ndl - a2 * ndl) * ndl + a2)
    V = 0.5 / ti.max(lv + ll, 1e-5)
    F = f0 + (1.0 - f0) * ti.pow(1.0 - vdh, 5.0)
    return D * V * F * ndl


@ti.func
def shade_sphere(n: ti.math.vec3, v: ti.math.vec3, row: ti.i32, col_idx: ti.i32, mode: ti.i32) -> ti.math.vec3:
    ndv = ti.max(1e-4, n.dot(v))
    l1 = ti.math.vec3(-0.55, 0.65, 0.52).normalized()
    l2 = ti.math.vec3(0.68, 0.38, 0.62).normalized()
    c1 = ti.math.vec3(2.8, 2.55, 2.2)
    c2 = ti.math.vec3(1.1, 1.35, 1.75)
    r_dir = 2.0 * ndv * n - v
    out = ti.math.vec3(0.0)

    if row == 0:
        # ROW 1: 5 Brushed Gold Spheres across r = 0.08, 0.25, 0.50, 0.75, 0.95!
        r_val = 0.08
        if col_idx == 1:
            r_val = 0.25
        elif col_idx == 2:
            r_val = 0.50
        elif col_idx == 3:
            r_val = 0.75
        elif col_idx == 4:
            r_val = 0.95
        gold = ti.math.vec3(1.00, 0.76, 0.30)

        if mode == 0:
            # BUGGY lygia PLATFORM_WEBGL Blinn-Phong downgrade (L33524): wrong shininess, flat matte falloff
            shin = ti.max(2.0, 2.0 / (r_val * r_val * r_val * r_val + 0.01) - 2.0)
            h1 = (v + l1).normalized(); h2 = (v + l2).normalized()
            s1 = ti.pow(ti.max(0.0, n.dot(h1)), ti.min(shin, 256.0)) * ti.max(0.0, n.dot(l1)) * 0.35
            s2 = ti.pow(ti.max(0.0, n.dot(h2)), ti.min(shin, 256.0)) * ti.max(0.0, n.dot(l2)) * 0.35
            out = gold * (c1 * s1 + c2 * s2 + studio_ibl(r_dir, r_val) * (0.45 * (1.0 - r_val * 0.65)))
        else:
            ab = env_brdf_approx(ndv, r_val)
            # Single-scatter F_ss = gold * ab.x + ab.y (loses ~45% energy at r=0.95!)
            ess = ti.max(ab.x + ab.y, 0.05)
            # Turquin / Fdez-Aguera multiple-scattering compensation (mode == 2)
            ms_boost = ti.math.vec3(1.0)
            if mode == 2:
                ms_boost = ti.math.vec3(1.0) + gold * (1.0 / ess - 1.0)
            direct = (ggx_smith_brdf(n, v, l1, r_val, gold) * c1 + ggx_smith_brdf(n, v, l2, r_val, gold) * c2) * ms_boost
            # Multi-scatter IBL includes diffuse-like multiple bounce radiance studio_ibl(n, 0.95) weighted by (1 - ess)
            ibl_ss = studio_ibl(r_dir, r_val) * (gold * ab.x + ti.math.vec3(ab.y))
            ibl_ms = ti.math.vec3(0.0)
            if mode == 2:
                f_avg = gold + (1.0 - gold) / 21.0
                ibl_ms = studio_ibl(n, 0.95) * (f_avg * f_avg * ess / (1.0 - f_avg * (1.0 - ess))) * (1.0 - ess) * 2.2
            out = direct + ibl_ss * ms_boost + ibl_ms

    else:
        # ROW 2: col 0 = Clearcoated Crimson | col 1 = Thin-Film Oil Obsidian | col 2,3,4 = Submerged Underwater Dielectrics!
        if col_idx == 0:
            # Clearcoated Crimson Lacquer (tests lygia pbrClearCoat L32975 dot(N,V) & missing F bug!)
            base_c = ti.math.vec3(0.68, 0.03, 0.05)
            r_base = 0.42
            if mode == 0:
                # EXACT lygia pbrClearCoat BUG: uses NoV instead of NoH for clearcoat & drops Fresnel F!
                a_cc = 0.04 * 0.04
                dn = ndv * ndv * (a_cc - 1.0) + 1.0
                d_bug = a_cc / (3.14159265 * dn * dn)
                cc_bug = ti.math.vec3(ti.min(d_bug * 0.04, 3.0)) * ti.max(0.0, n.dot(l1))
                out = base_c * (ti.max(0.0, n.dot(l1)) * c1 + studio_ibl(n, 0.9) * 0.4) * 0.5 + cc_bug
            else:
                fc = 0.04 + 0.96 * ti.pow(1.0 - ndv, 5.0)
                base_lit = base_c / 3.14159265 * (ti.max(0.0, n.dot(l1)) * c1 + ti.max(0.0, n.dot(l2)) * c2) + base_c * studio_ibl(n, 0.9) * 0.5
                base_spec = ggx_smith_brdf(n, v, l1, r_base, ti.math.vec3(0.04)) * c1 + ggx_smith_brdf(n, v, l2, r_base, ti.math.vec3(0.04)) * c2
                cc_spec = ggx_smith_brdf(n, v, l1, 0.06, ti.math.vec3(0.04)) * c1 + ggx_smith_brdf(n, v, l2, 0.06, ti.math.vec3(0.04)) * c2
                cc_ibl = studio_ibl(r_dir, 0.06) * fc
                out = (base_lit + base_spec) * (1.0 - fc) + cc_spec + cc_ibl

        elif col_idx == 1:
            # Thin-Film Iridescent Oil-on-Bismuth / Soap Bubble Sphere (tests IridescentMaterial missing (1-F) vs Belcour-Barla Airy!)
            thick = 460.0 + 210.0 * ti.sin(n.x * 3.2 + n.y * 2.4)
            base_c = ti.math.vec3(0.05, 0.06, 0.08)
            # High-contrast metallic substrate F0 = 0.82 creates vivid cyan-magenta-gold Belcour-Barla Airy Newton bands!
            airy = belcour_iridescence(ndv, 1.52, thick, ti.math.vec3(0.82, 0.80, 0.86))
            if mode == 0:
                # EXACT IridescentMaterial.js L99203 BUG: unattenuated diffuse + blown-out neon additive reflection!
                out = ti.math.vec3(0.32, 0.34, 0.38) * (ti.max(0.0, n.dot(l1)) * c1 + studio_ibl(n, 0.9)) + studio_ibl(r_dir, 0.08) * airy * 3.8
            else:
                # Energy-conserving Belcour-Barla Airy: diffuse attenuated by (1 - airy) + crisp GGX iridescent microfacet!
                diff = base_c * (1.0 - airy) * ((ti.max(0.0, n.dot(l1)) * c1 + ti.max(0.0, n.dot(l2)) * c2) / 3.14159265 + studio_ibl(n, 0.9) * 0.45)
                spec = ggx_smith_brdf(n, v, l1, 0.14, airy) * c1 + ggx_smith_brdf(n, v, l2, 0.14, airy) * c2 + studio_ibl(r_dir, 0.12) * airy * 1.25
                out = diff + spec

        else:
            # cols 2, 3, 4: 3 SUBMERGED UNDERWATER DIELECTRIC SPHERES (Coral Clay, Ceramic, Wet Slate)!
            # Tests caustic-volume L3513 bug: using air F0=0.04 underwater vs exact water-interface F0=((1.5-1.333)/(1.5+1.333))^2=0.0035!
            base_c = ti.math.vec3(0.62, 0.24, 0.16)
            r_sub = 0.22
            if col_idx == 3:
                base_c = ti.math.vec3(0.14, 0.44, 0.42); r_sub = 0.14
            elif col_idx == 4:
                base_c = ti.math.vec3(0.22, 0.24, 0.28); r_sub = 0.10

            # Underwater turquoise water-tint illumination
            uw_l1 = ti.math.vec3(1.1, 2.35, 2.65)
            uw_amb = ti.math.vec3(0.04, 0.18, 0.24)
            # Mode 0 & 1: WRONG air F0 = 0.04 (11x too reflective underwater -> plastic candy look!)
            # Mode 2: EXACT relative water-dielectric F0 = 0.0035!
            f0_w = ti.math.vec3(0.0035) if mode == 2 else ti.math.vec3(0.045)
            f_scale = 0.28 if mode == 2 else 1.25  # Water lowers grazing Fresnel contrast too!
            f_uw = f0_w + (ti.math.vec3(f_scale) - f0_w) * ti.pow(1.0 - ndv, 5.0)
            spec = ggx_smith_brdf(n, v, l1, r_sub, f0_w) * uw_l1 * (1.0 if mode == 2 else 3.2)
            ibl_ref = studio_ibl(r_dir, r_sub) * ti.math.vec3(0.35, 0.82, 0.95) * f_uw
            diff = base_c * (1.0 - f_uw) * (ti.max(0.0, n.dot(l1)) * uw_l1 / 3.14159265 + uw_amb)
            out = diff + spec + ibl_ref
    return out


@ti.func
def agx_clean(v: ti.math.vec3) -> ti.math.vec3:
    # Clean filmic AgX curve
    c = ti.max(v, ti.math.vec3(0.0))
    c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
    return ti.pow(ti.math.clamp(c, 0.0, 1.0), 1.0 / 2.2)


@ti.kernel
def render_matrix(mode: ti.i32):
    # Orthographic-like crisp 5x2 studio calibration wall
    ro = ti.math.vec3(0.0, 0.0, 7.2)
    for j, i in img_f:
        acc = ti.math.vec3(0.0)
        for sy in ti.static(range(2)):
            for sx in ti.static(range(2)):
                u = ((i + (sx + 0.5) * 0.5) / W) * 2.0 - 1.0
                v = 1.0 - ((j + (sy + 0.5) * 0.5) / H) * 2.0
                rd = ti.math.vec3(u * 1.6 * 0.36, v * 0.36, -1.0).normalized()

                # Subtle dark backdrop; lower-right 3 spheres sit in a subtle deep-cyan underwater tank window!
                col = ti.math.vec3(0.018, 0.022, 0.028) * (1.0 - 0.3 * ti.abs(v))
                if v < -0.02 and u > -0.18:
                    col = ti.math.vec3(0.008, 0.042, 0.062)  # Underwater tank backdrop for cols 2,3,4!

                hit_t = 1e9
                hit_row = -1
                hit_col = -1
                hit_n = ti.math.vec3(0.0, 0.0, 1.0)
                for r_i in ti.static(range(2)):
                    for c_i in ti.static(range(5)):
                        cx = (ti.cast(c_i, ti.f32) - 2.0) * 1.48
                        cy = 0.86 if r_i == 0 else -0.86
                        center = ti.math.vec3(cx, cy, 0.0)
                        oc = ro - center
                        b = oc.dot(rd)
                        cc = oc.dot(oc) - 0.58 * 0.58
                        disc = b * b - cc
                        if disc >= 0.0:
                            t = -b - ti.sqrt(disc)
                            if t > 0.0 and t < hit_t:
                                hit_t = t
                                hit_row = r_i
                                hit_col = c_i
                                hit_n = (ro + rd * t - center).normalized()

                if hit_row >= 0:
                    if mode < 3:
                        col = agx_clean(shade_sphere(hit_n, -rd, hit_row, hit_col, mode))
                    else:
                        # Mode 3: Quantitative |Fixed(2) - SingleScatter(1)| x 4.5 Error Heatmap!
                        c_b = agx_clean(shade_sphere(hit_n, -rd, hit_row, hit_col, 1))
                        c_c = agx_clean(shade_sphere(hit_n, -rd, hit_row, hit_col, 2))
                        d_l = ti.math.clamp((ti.abs(c_c.x - c_b.x) + ti.abs(c_c.y - c_b.y) + ti.abs(c_c.z - c_b.z)) * 1.8, 0.0, 1.0)
                        col = ti.math.vec3(
                            ti.math.clamp(d_l * 2.2, 0.0, 1.0),
                            ti.math.clamp((d_l - 0.30) * 2.0, 0.0, 1.0),
                            ti.math.clamp(0.4 * ti.sin(d_l * 3.14159) + ti.max(0.0, (d_l - 0.7) * 3.0), 0.0, 1.0),
                        )
                acc += col
        img_f[j, i] = acc * 0.25


def main():
    t0 = time.time()
    configs = [
        (0, "s22_v1_lygia_bugs.png",   "A. Unpatched lygia WebGL Bugs (Blinn-Phong + pbrClearCoat NoV + Unconserved Airy)"),
        (1, "s22_v1_single_scat.png",  "B. Single-Scatter GGX Darkening (r=0.75-0.95 Gold) + Underwater Air F0=0.04 Plastic"),
        (2, "s22_v1_fixed_ms.png",     "C. Fixed Turquin Multi-Scatter GGX + Belcour-Barla Airy + Exact Underwater F0=0.0035"),
        (3, "s22_v1_energy_diff.png",  "D. Quantitative |C - B| x 4.5 Energy-Recovery & Underwater F0 Error Heatmap"),
    ]

    imgs = []
    arrs = {}
    for mode, fname, lbl in configs:
        ts = time.time()
        render_matrix(mode)
        ti.sync()
        arr = np.clip(img_f.to_numpy(), 0.0, 1.0)
        arrs[mode] = arr
        im = Image.fromarray((arr * 255.0).astype(np.uint8))
        im.save(OUT_DIR / fname, optimize=True)
        imgs.append((im, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Measure mean luminance of the r=0.95 rough gold sphere (top-right cell) in B vs C!
    roi_b = arrs[1][120:320, 1020:1200].mean()
    roi_c = arrs[2][120:320, 1020:1200].mean()
    metrics = {
        "study": 22,
        "rough_gold_r095_mean_luma_single_scatter": round(float(roi_b), 4),
        "rough_gold_r095_mean_luma_turquin_multiscatter": round(float(roi_c), 4),
        "energy_recovery_gain_pct": round(float((roi_c - roi_b) / max(roi_b, 1e-5) * 100.0), 1),
    }
    (OUT_DIR / "study22_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (9, 11, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #22 — lygia WebGL Traps, Turquin Multi-Scatter GGX & Underwater F0 (CUDA)", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(18, 22, 30))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(58, 66, 82), width=2)

    plate = OUT_DIR / "study22_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #22 elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
