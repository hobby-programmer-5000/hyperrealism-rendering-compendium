#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #24 (threejs-caustics & WaterThreeJS Ocean/Caustic Porting Traps + 120-Frame MP4)
Empirical before/after verification of real water/caustics bugs audited in `C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - Panel A: Unpatched `threejs-caustics` Traps (`fresnelBias=0.1, power=2` metallic water L97362 + zero Beer-Lambert L97160 + cross-blur)
  - Panel B: `WaterThreeJS` Grid Nyquist Aliasing (10m quantized facets L132965) + Unscaled Shoreline Refraction Seam (L132828) + Missing Smith V
  - Panel C: Fixed Multi-Octave Ocean + Exact `F0=0.02` + Beer-Lambert + Smooth Shoreline Fade + 3-Channel RGB Dispersive Jacobian Caustics (L7430)
  - Panel D: Fixed Underwater Snell's Window (`48.6 deg` TIR) + 28-Step Caustic-Driven Volumetric God-Rays + 120-Frame MP4!
"""
import json
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import taichi as ti
from PIL import Image, ImageDraw, ImageFont

ti.init(arch=ti.cuda)

W, H = 1280, 800
W_VID, H_VID = 960, 600
OUT_DIR = Path("/workspace/outputs/study24")
OUT_DIR.mkdir(parents=True, exist_ok=True)

img_f = ti.Vector.field(3, dtype=ti.f32, shape=(H, W))
vid_f = ti.Vector.field(3, dtype=ti.f32, shape=(H_VID, W_VID))


@ti.func
def wave_height(xz: ti.math.vec2, t: ti.f32, coarse_alias: ti.i32) -> ti.f32:
    q = xz
    if coarse_alias == 1:
        # Reproduces WaterThreeJS L132965 10m uniform-grid Nyquist faceting!
        q = ti.floor(xz * 1.4) / 1.4
    h = 0.0
    h += 0.055 * ti.sin(q.x * 1.3 + q.y * 0.8 + t * 1.8)
    h += 0.038 * ti.sin(-q.x * 2.1 + q.y * 1.9 + t * 2.4)
    h += 0.022 * ti.sin(q.x * 3.7 - q.y * 2.6 + t * 3.2)
    h += 0.012 * ti.sin(q.x * 6.5 + q.y * 5.2 - t * 4.1)
    h += 0.006 * ti.sin(-q.x * 11.0 + q.y * 9.5 + t * 5.3)
    return h


@ti.func
def wave_normal(xz: ti.math.vec2, t: ti.f32, coarse_alias: ti.i32) -> ti.math.vec3:
    e = 0.04 if coarse_alias == 0 else 0.35
    hx = wave_height(xz + ti.math.vec2(e, 0.0), t, coarse_alias) - wave_height(xz - ti.math.vec2(e, 0.0), t, coarse_alias)
    hz = wave_height(xz + ti.math.vec2(0.0, e), t, coarse_alias) - wave_height(xz - ti.math.vec2(0.0, e), t, coarse_alias)
    return ti.math.vec3(-hx, 2.0 * e, -hz).normalized()


@ti.func
def seabed_height(xz: ti.math.vec2) -> ti.f32:
    # Gently sloping sandy cove rising to a rocky shoreline island on the right!
    slope = -2.2 + 0.32 * xz.x + 0.14 * xz.y
    island = 2.35 * ti.exp(-((xz.x - 3.6) ** 2 + (xz.y + 4.2) ** 2) * 0.14)
    ripples = 0.035 * ti.sin(xz.x * 4.5 + 0.6 * ti.sin(xz.y * 2.0))
    return slope + island + ripples


@ti.func
def refract_bed_shift(n: ti.math.vec3, sun_dir: ti.math.vec3, eta: ti.f32, depth: ti.f32) -> ti.math.vec2:
    l_in = -sun_dir
    cos_i = -l_in.dot(n)
    k = ti.max(0.0, 1.0 - eta * eta * (1.0 - cos_i * cos_i))
    r = eta * l_in + (eta * cos_i - ti.sqrt(k)) * n
    return ti.math.vec2(r.x, r.z) * (depth / ti.max(-r.y, 0.15))


@ti.func
def eval_jacobian_caustic(p_bed: ti.math.vec3, sun_dir: ti.math.vec3, t: ti.f32, ior: ti.f32) -> ti.f32:
    """Analytic refracted Jacobian flux focusing on seabed p_bed (caustic-volume L2196-L2261)."""
    depth = ti.max(0.05, -p_bed.y)
    surf_xz = ti.math.vec2(p_bed.x, p_bed.z) + ti.math.vec2(sun_dir.x, sun_dir.z) * (depth / ti.max(sun_dir.y, 0.2))
    eps = 0.055
    n0 = wave_normal(surf_xz, t, 0)
    nx = wave_normal(surf_xz + ti.math.vec2(eps, 0.0), t, 0)
    nz = wave_normal(surf_xz + ti.math.vec2(0.0, eps), t, 0)
    eta = 1.0 / ior
    p0 = surf_xz + refract_bed_shift(n0, sun_dir, eta, depth)
    px = (surf_xz + ti.math.vec2(eps, 0.0)) + refract_bed_shift(nx, sun_dir, eta, depth)
    pz = (surf_xz + ti.math.vec2(0.0, eps)) + refract_bed_shift(nz, sun_dir, eta, depth)
    dpdx = px - p0
    dpdz = pz - p0
    new_area = ti.abs(dpdx.x * dpdz.y - dpdx.y * dpdz.x)
    old_area = eps * eps
    return ti.min(old_area / ti.max(new_area, 1e-4), 10.0)


@ti.func
def eval_rgb_caustics(p_bed: ti.math.vec3, sun_dir: ti.math.vec3, t: ti.f32, dispersed: ti.i32) -> ti.math.vec3:
    res = ti.math.vec3(1.0)
    if dispersed == 1:
        # Exact caustic-volume L7430 RGB dispersion IORs [1.3310, 1.3340, 1.3380]!
        cr = eval_jacobian_caustic(p_bed, sun_dir, t, 1.3310)
        cg = eval_jacobian_caustic(p_bed, sun_dir, t, 1.3340)
        cb = eval_jacobian_caustic(p_bed, sun_dir, t, 1.3380)
        res = ti.math.vec3(cr, cg, cb)
    else:
        c0 = eval_jacobian_caustic(p_bed, sun_dir, t, 1.3330)
        res = ti.math.vec3(c0)
    return res


@ti.func
def eval_sky(rd: ti.math.vec3, sun_dir: ti.math.vec3) -> ti.math.vec3:
    y = ti.max(0.0, rd.y)
    mu = ti.max(0.0, rd.dot(sun_dir))
    zen = ti.math.vec3(0.06, 0.22, 0.56)
    hor = ti.math.vec3(0.56, 0.78, 0.96)
    col = hor * ti.exp(-y * 3.5) + zen * (1.0 - ti.exp(-y * 3.5))
    col += ti.math.vec3(1.0, 0.92, 0.72) * (ti.pow(mu, 24.0) * 0.45 + ti.pow(mu, 420.0) * 8.0)
    return col


@ti.func
def tonemap_agx(c: ti.math.vec3) -> ti.math.vec3:
    x = ti.max(c, ti.math.vec3(0.0))
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return ti.pow(ti.math.clamp(x, 0.0, 1.0), 1.0 / 2.2)


@ti.func
def render_pixel_ocean(u: ti.f32, v: ti.f32, mode: ti.i32, t: ti.f32) -> ti.math.vec3:
    sun_dir = ti.math.vec3(-0.35, 0.58, -0.73).normalized()
    col = ti.math.vec3(0.0)

    if mode < 3:
        # Above-water coastal cove camera looking across ocean + shallow sandy shore + dark coastal rock!
        ro = ti.math.vec3(-0.4, 2.05, 3.8)
        tgt = ti.math.vec3(0.9, -0.35, -3.5)
        fwd = (tgt - ro).normalized()
        right = fwd.cross(ti.math.vec3(0.0, 1.0, 0.0)).normalized()
        up = right.cross(fwd).normalized()
        rd = (fwd + right * (u * 1.6 * 0.44) + up * (v * 0.44)).normalized()

        col = eval_sky(rd, sun_dir)

        # Intersect water plane y = 0 + wave_height
        t_w = 1e9
        hit_w = 0
        if rd.y < -1e-4:
            tw0 = -ro.y / rd.y
            if tw0 > 0.0 and tw0 < 45.0:
                t_w = tw0
                hit_w = 1

        # Raymarch seabed / rocky island
        t_b = 1e9
        hit_b = 0
        tb = 0.5
        for _ in range(90):
            pb = ro + rd * tb
            bh = seabed_height(ti.math.vec2(pb.x, pb.z))
            if pb.y < bh:
                t_b = tb
                hit_b = 1
                break
            tb += ti.max(0.04, (pb.y - bh) * 0.5)
            if tb > 45.0:
                break

        if hit_b == 1 and t_b < t_w:
            # Exposed coastal sand/rock island above water!
            p = ro + rd * t_b
            eps = 0.04
            hx = seabed_height(ti.math.vec2(p.x + eps, p.z)) - seabed_height(ti.math.vec2(p.x - eps, p.z))
            hz = seabed_height(ti.math.vec2(p.x, p.z + eps)) - seabed_height(ti.math.vec2(p.x, p.z - eps))
            n = ti.math.vec3(-hx, 2.0 * eps, -hz).normalized()
            ndl = ti.max(0.0, n.dot(sun_dir))
            # Wet darkened sand near waterline (y < 0.25)
            wet = 1.0 - ti.math.clamp(p.y / 0.25, 0.0, 1.0)
            sand_c = ti.math.vec3(0.56, 0.48, 0.36) * (1.0 - 0.55 * wet)
            col = sand_c * (ti.math.vec3(2.2, 2.0, 1.7) * ndl + ti.math.vec3(0.22, 0.32, 0.46))
        elif hit_w == 1:
            pw = ro + rd * t_w
            coarse = 1 if mode == 1 else 0
            nw = wave_normal(ti.math.vec2(pw.x, pw.z), t, coarse)
            v_dir = -rd
            ndv = ti.max(0.001, nw.dot(v_dir))

            # Refracted underwater seabed depth & color
            thickness = ti.max(0.0, pw.y - seabed_height(ti.math.vec2(pw.x, pw.z)))
            # Shoreline refraction offset trap: Mode 1 uses UNSCALED offset (WaterThreeJS L132828 -> seam!)
            # Mode 2 smoothly scales offset to 0 as thickness -> 0!
            ref_scale = 0.65 if mode == 1 else 0.55 * ti.math.clamp(thickness / 1.4, 0.0, 1.0)
            p_bed_xz = ti.math.vec2(pw.x, pw.z) + ti.math.vec2(nw.x, nw.z) * ref_scale
            p_bed = ti.math.vec3(p_bed_xz.x, seabed_height(p_bed_xz), p_bed_xz.y)

            if mode == 0:
                # EXACT threejs-caustics BUGS (L97160, L97362): flat cyan floor, zero Beer-Lambert, metallic fresnelBias=0.1, power=2!
                caus = eval_rgb_caustics(p_bed, sun_dir, t, 0) * 0.55
                bed_col = ti.math.vec3(0.4, 0.9, 1.0) * 0.65 + caus
                fres = ti.math.clamp(0.10 + 1.0 * ti.pow(1.0 - ndv, 2.0), 0.0, 1.0)
                refl = eval_sky(rd - 2.0 * rd.dot(nw) * nw, sun_dir)
                col = bed_col * (1.0 - fres) + refl * fres
            else:
                # Mode 1 (Aliased + unscaled shore + missing Smith V) vs Mode 2 (Fixed!)
                caus = eval_rgb_caustics(p_bed, sun_dir, t, 1 if mode == 2 else 0)
                # Beer-Lambert optical extinction along underwater depth
                abs_rgb = ti.math.vec3(0.45, 0.09, 0.04)
                trans_w = ti.exp(-abs_rgb * ti.max(0.0, -p_bed.y) * 1.15)
                sand_bed = ti.math.vec3(0.54, 0.46, 0.34) * (0.45 + 0.55 * caus * 0.65)
                deep_scatter = ti.math.vec3(0.015, 0.14, 0.22)
                under_col = sand_bed * trans_w + deep_scatter * (1.0 - trans_w)

                # Exact water Schlick Fresnel F0 = 0.02
                fres = 0.02 + 0.98 * ti.pow(1.0 - ndv, 5.0)
                refl = eval_sky(rd - 2.0 * rd.dot(nw) * nw, sun_dir)

                # Sun GGX glints (Mode 1 omits Smith V -> blown out plastic stripes! Mode 2 includes height-correlated Smith V!)
                h = (v_dir + sun_dir).normalized()
                ndh = ti.max(0.0, nw.dot(h))
                ndl = ti.max(0.0, nw.dot(sun_dir))
                a = 0.055 * 0.055
                a2 = a * a
                dn = ndh * ndh * (a2 - 1.0) + 1.0
                D = a2 / (3.14159265 * dn * dn)
                glint = ti.math.vec3(0.0)
                if mode == 1:
                    glint = ti.math.vec3(1.0, 0.92, 0.72) * D * fres * ndl * 3.0  # WaterThreeJS L132853 bug!
                else:
                    lv = ndl * ti.sqrt((ndv - a2 * ndv) * ndv + a2)
                    ll = ndv * ti.sqrt((ndl - a2 * ndl) * ndl + a2)
                    V = 0.5 / ti.max(lv + ll, 1e-4)
                    glint = ti.math.vec3(1.0, 0.92, 0.72) * D * V * fres * ndl * 4.5

                # Subtle shoreline foam band
                foam = ti.math.clamp(1.0 - thickness / 0.22, 0.0, 1.0) * 0.65
                col = under_col * (1.0 - fres) + refl * fres + glint
                col = col * (1.0 - foam) + ti.math.vec3(0.88, 0.93, 0.96) * foam
    else:
        # Mode 3 (Panel D): UNDERWATER SNELL'S WINDOW (48.6 deg TIR) + 28-STEP CAUSTIC VOLUMETRIC GOD-RAYS!
        ro = ti.math.vec3(-0.2, -1.65, 2.2)
        tgt = ti.math.vec3(0.0, -0.35, -3.5)
        fwd = (tgt - ro).normalized()
        right = fwd.cross(ti.math.vec3(0.0, 1.0, 0.0)).normalized()
        up = right.cross(fwd).normalized()
        rd = (fwd + right * (u * 1.6 * 0.54) + up * (v * 0.54)).normalized()

        t_max = 14.0
        base = ti.math.vec3(0.01, 0.12, 0.20)
        if rd.y > 1e-4:
            # Looking UP at underside of ocean surface -> exact 48.6 deg Snell's Window + TIR!
            ts = -ro.y / rd.y
            if ts > 0.0 and ts < 22.0:
                t_max = ts
                ps = ro + rd * ts
                ns = -wave_normal(ti.math.vec2(ps.x, ps.z), t, 0)
                eta = 1.333  # water -> air!
                cos_i = ti.max(0.0, -rd.dot(ns))
                k_tir = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
                if k_tir > 0.0:
                    # Inside 48.6 deg Snell's Window -> see refracted sunlit sky!
                    refr_air = eta * rd + (eta * cos_i - ti.sqrt(k_tir)) * ns
                    f_in = 0.02 + 0.98 * ti.pow(1.0 - cos_i, 5.0)
                    sky_c = eval_sky(refr_air.normalized(), sun_dir) * 1.35
                    tir_c = ti.math.vec3(0.02, 0.22, 0.34)
                    base = sky_c * (1.0 - f_in) + tir_c * f_in
                else:
                    # Total Internal Reflection outside 48.6 deg cone -> shimmering emerald-teal underside!
                    base = ti.math.vec3(0.015, 0.16, 0.26) * (0.65 + 0.55 * ti.abs(ns.x))
        else:
            # Looking DOWN at sandy seabed illuminated by RGB dispersive caustics!
            tb = (-2.6 - ro.y) / ti.min(rd.y, -1e-4)
            if tb > 0.0 and tb < 20.0:
                t_max = tb
                pb = ro + rd * tb
                caus = eval_rgb_caustics(pb, sun_dir, t, 1)
                base = ti.math.vec3(0.42, 0.38, 0.30) * (0.25 + 0.75 * caus * 0.75)

        # Underwater Beer-Lambert fog + 28-step caustic-driven volumetric god-rays!
        abs_uw = ti.math.vec3(0.24, 0.065, 0.038)
        tr_dist = ti.exp(-abs_uw * t_max)
        fog_c = ti.math.vec3(0.01, 0.14, 0.24)
        col = base * tr_dist + fog_c * (1.0 - tr_dist)

        N_GR = 28
        ds = ti.min(t_max, 9.0) / N_GR
        mu = rd.dot(sun_dir)
        g = 0.72
        ph = (1.0 - g * g) / (4.0 * 3.14159265 * ti.pow(1.0 + g * g - 2.0 * g * mu, 1.5))
        gr = ti.math.vec3(0.0)
        for s in range(N_GR):
            tg = (s + 0.5) * ds
            pg = ro + rd * tg
            if pg.y < -0.02:
                c_g = eval_rgb_caustics(pg, sun_dir, t, 1)
                att = ti.exp(-abs_uw * (tg - pg.y * 0.6))
                gr += c_g * att * ds * 0.065 * (0.35 + 1.4 * ph)
        col += gr

    return tonemap_agx(col)


@ti.kernel
def render_still(mode: ti.i32, t: ti.f32):
    for j, i in img_f:
        acc = ti.math.vec3(0.0)
        for sy in ti.static(range(2)):
            for sx in ti.static(range(2)):
                u = ((i + (sx + 0.5) * 0.5) / W) * 2.0 - 1.0
                v = 1.0 - ((j + (sy + 0.5) * 0.5) / H) * 2.0
                acc += render_pixel_ocean(u, v, mode, t)
        img_f[j, i] = acc * 0.25


@ti.kernel
def render_video_frame(t: ti.f32):
    for j, i in vid_f:
        u = ((i + 0.5) / W_VID) * 2.0 - 1.0
        v = 1.0 - ((j + 0.5) / H_VID) * 2.0
        vid_f[j, i] = render_pixel_ocean(u, v, 3, t)


def main():
    t0 = time.time()
    configs = [
        (0, "s24_v1_threejs_caustics_bugs.png", "A. Unpatched threejs-caustics (fresnelBias=0.1 Metal Water + Zero Beer-Lambert)"),
        (1, "s24_v1_waterthreejs_bugs.png",     "B. WaterThreeJS Bugs (10m Grid Aliasing + Unscaled Shore Seam + No Smith V)"),
        (2, "s24_v1_fixed_ocean_caustics.png",  "C. Fixed Smooth Ocean + F0=0.02 + Smooth Shore + RGB Dispersive Jacobian Caustics"),
        (3, "s24_v1_snell_godrays.png",         "D. Underwater Snell's Window (48.6 deg TIR) + 28-Step Caustic Volumetric God-Rays"),
    ]

    imgs = []
    for mode, fname, lbl in configs:
        ts = time.time()
        render_still(mode, 1.6)
        ti.sync()
        arr = (np.clip(img_f.to_numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
        im = Image.fromarray(arr)
        im.save(OUT_DIR / fname, optimize=True)
        imgs.append((im, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (7, 11, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #24 — threejs-caustics, WaterThreeJS Aliasing & Snell Window Lab (CUDA)", fill=(236, 244, 250), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(14, 22, 32))
        draw.text((x + 12, y + 13), lbl, fill=(224, 238, 248), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(46, 68, 90), width=2)

    plate = OUT_DIR / "study24_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[OK] {plate}")

    tv = time.time()
    writer = imageio.get_writer(str(OUT_DIR / "study24_caustics_porting_lab.mp4"), fps=30, codec="libx264", quality=8)
    for f in range(120):
        render_video_frame(f * 0.05)
        ti.sync()
        writer.append_data((np.clip(vid_f.to_numpy(), 0.0, 1.0) * 255.0).astype(np.uint8))
    writer.close()
    print(f"[DONE] Study #24 MP4 (120f in {time.time()-tv:.2f}s) | Total: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
