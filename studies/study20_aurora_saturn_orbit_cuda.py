#!/usr/bin/env python3
"""
Hyperrealism Study #20 (100 km - 100,000 km Orbital Astrophysics & Magnetospheric Aurora) — RunPod RTX 4090 Taichi CUDA
Grand Finale: Curved Planetary Horizon, Rayleigh-Mie Atmospheric Limb, 3D Dipole Aurora Borealis Curtains (557.7nm / 630.0nm / 427.8nm)
& Backlit Saturnian Ice Rings with Cassini/Encke Gaps & Umbral Planet Shadow + 120-Frame Orbital MP4!
  - Pure analytical ray-sphere + ray-plane + 3D spherical-shell volumetric raymarching on RTX 4090 CUDA!
  - Exact atmospheric optical depth along curved planetary limb (Rayleigh blue + ozone twilight + Mie forward sun glow)
  - 3D volumetric Aurora Borealis curtains undulating along geomagnetic latitude shells (100-350 km altitude):
      * 427.8 nm ionized N2+ electric violet bottom fringe (95-115 km)
      * 557.7 nm forbidden atomic oxygen [OI] luminous emerald-green main ribbon (110-210 km)
      * 630.0 nm high-altitude atomic oxygen [OI] crimson-magenta upper streamers (200-340 km)
  - Sweeping tilted Saturnian ice-ring plane with multi-band albedo, Cassini & Encke divisions, Mie ice shimmer & exact planet umbra!
  - 4 Scientific A/B Regimes (1280x800 4xSSAA) + 120-frame silky orbital animation (study20_aurora_orbit.mp4):
    A. Airless Vacuum Planet Horizon (No Atmosphere / No Aurora / No Rings)
    B. Curved Rayleigh-Mie Atmospheric Limb + Ozone Twilight Band + City Night-Lights & Clouds
    C. Full 3D Magnetospheric Aurora Borealis Curtains (557.7nm O + 630.0nm O + 427.8nm N2+ over Night Limb!)
    D. Exoplanet Grand Finale — Backlit Saturnian Ice Rings + Cassini Division + Planet Umbral Shadow + Polar Aurora!
"""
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
OUT_DIR = Path("/workspace/outputs/study20")
OUT_DIR.mkdir(parents=True, exist_ok=True)

img_f = ti.Vector.field(3, dtype=ti.f32, shape=(H, W))
vid_f = ti.Vector.field(3, dtype=ti.f32, shape=(H_VID, W_VID))

# Planetary geometry in normalized units (1.0 = 6371 km Earth radius -> atmosphere = 1.0 + 0.048!)
R_PLANET = 1.0
R_ATMO = 1.055
R_AUR_BOT = 1.018   # ~110 km
R_AUR_TOP = 1.135   # Tall sweeping 3D magnetospheric curtains towering visibly above the curved horizon!


@ti.func
def hash21(p: ti.math.vec2) -> ti.f32:
    # Smooth seamless float hash for all positive and negative coordinates
    h = p.dot(ti.math.vec2(127.1, 311.7))
    return ti.math.fract(ti.sin(h) * 43758.5453123)


@ti.func
def hash31(p: ti.math.vec3) -> ti.f32:
    p = ti.math.fract(p * 0.1031)
    p += p.dot(ti.math.vec3(p.y, p.z, p.x) + 33.33)
    return ti.math.fract((p.x + p.y) * p.z)


@ti.func
def vnoise2(p: ti.math.vec2) -> ti.f32:
    i = ti.floor(p)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)
    a = hash21(i)
    b = hash21(i + ti.math.vec2(1.0, 0.0))
    c = hash21(i + ti.math.vec2(0.0, 1.0))
    d = hash21(i + ti.math.vec2(1.0, 1.0))
    return (a * (1.0 - u.x) + b * u.x) * (1.0 - u.y) + (c * (1.0 - u.x) + d * u.x) * u.y


@ti.func
def fbm2(p: ti.math.vec2) -> ti.f32:
    v = 0.0
    a = 0.5
    q = p
    for _ in range(5):
        v += a * vnoise2(q)
        q = ti.math.vec2(q.x * 1.68 - q.y * 1.12, q.x * 1.12 + q.y * 1.68) + ti.math.vec2(7.3, 13.1)
        a *= 0.5
    return v


@ti.func
def ray_sphere(ro: ti.math.vec3, rd: ti.math.vec3, rad: ti.f32) -> ti.math.vec2:
    b = ro.dot(rd)
    c = ro.dot(ro) - rad * rad
    h = b * b - c
    res = ti.math.vec2(-1.0, -1.0)
    if h >= 0.0:
        sh = ti.sqrt(h)
        res = ti.math.vec2(-b - sh, -b + sh)
    return res


@ti.func
def starfield(rd: ti.math.vec3) -> ti.math.vec3:
    col = ti.math.vec3(0.001, 0.0015, 0.003)
    # Subtle Milky Way galactic dust band
    gal_lat = ti.abs(rd.y * 0.65 + rd.x * 0.55 - rd.z * 0.52)
    mw = ti.exp(-gal_lat * 5.5) * fbm2(ti.math.vec2(ti.atan2(rd.z, rd.x) * 3.5, rd.y * 5.0))
    col += ti.math.vec3(0.025, 0.032, 0.055) * mw

    # Multi-scale crisp pinprick starfield (blackbody blue-white to warm amber stars)
    for layer in ti.static(range(2)):
        scale = 180.0 if layer == 0 else 360.0
        p = rd * scale
        cid = ti.floor(p)
        f = p - cid - 0.5
        rnd = hash31(cid)
        if rnd > 0.965:
            d2 = f.dot(f)
            bright = ti.exp(-d2 * 42.0) * ti.pow((rnd - 0.965) / 0.035, 1.8) * (1.8 if layer == 0 else 0.9)
            temp = hash31(cid + ti.math.vec3(19.1, 7.3, 41.7))
            scol = ti.math.vec3(0.72, 0.85, 1.0) * (1.0 - temp) + ti.math.vec3(1.0, 0.82, 0.58) * temp
            col += scol * bright
    return col


@ti.func
def sample_rings(p: ti.math.vec3, sun_dir: ti.math.vec3) -> ti.math.vec4:
    """Evaluate Saturnian ice ring radial structure (C, B, Cassini Division, A, Encke Gap) + planet umbra shadow!"""
    r = ti.sqrt(p.x * p.x + p.z * p.z)
    # Rings span r in [1.24, 2.38] planetary radii
    alpha = 0.0
    col = ti.math.vec3(0.0)
    if 1.24 < r < 2.38:
        # Fine concentric icy ringlets
        fine = 0.5 + 0.5 * ti.sin(r * 165.0 + 1.4 * ti.sin(r * 38.0))
        med = 0.5 + 0.5 * ti.sin(r * 46.0 - 0.8 * ti.cos(r * 19.0))
        # Inner translucent C-ring (1.24..1.52)
        if r < 1.52:
            t_c = (r - 1.24) / 0.28
            alpha = (0.14 + 0.24 * t_c) * (0.72 + 0.28 * fine)
            col = ti.math.vec3(0.38, 0.42, 0.52)
        # Rich golden-cream banded B-ring (1.52..1.93)
        elif r < 1.93:
            alpha = (0.72 + 0.22 * med) * (0.80 + 0.20 * fine)
            col = ti.math.vec3(0.74, 0.65, 0.52) * (0.78 + 0.22 * med)
        # Iconic dark Cassini Division (1.93..2.025)
        elif r < 2.025:
            alpha = 0.035 * (0.6 + 0.4 * fine)
            col = ti.math.vec3(0.32, 0.36, 0.46)
        # Outer A-ring with crisp Encke Gap at r=2.275 (2.025..2.38)
        else:
            edge = ti.min(1.0, (2.38 - r) / 0.05)
            encke = 1.0 - 0.94 * ti.exp(-ti.pow((r - 2.275) / 0.011, 2.0))
            alpha = (0.54 + 0.18 * med) * (0.78 + 0.22 * fine) * edge * encke
            col = ti.math.vec3(0.62, 0.62, 0.66)

        # EXACT PLANET UMBRAL SHADOW cast onto the rings!
        sh = ray_sphere(p, sun_dir, R_PLANET)
        shadow = 1.0
        if sh.x > 0.0:
            shadow = 0.04  # Deep cosmic umbral shadow across the right side of the rings!
        else:
            b_sh = p.dot(sun_dir)
            if b_sh < 0.0:
                d_perp = ti.sqrt(ti.max(0.0, p.dot(p) - b_sh * b_sh))
                pen = ti.math.clamp((d_perp - R_PLANET) / 0.028, 0.0, 1.0)
                shadow = 0.04 + 0.96 * pen
        col *= shadow * 0.72
    return ti.math.vec4(col.x, col.y, col.z, alpha)


@ti.func
def sample_aurora_density(p: ti.math.vec3, t_anim: ti.f32) -> ti.math.vec4:
    """
    3D volumetric Aurora Borealis curtain emission along curved geomagnetic ovals (100-350 km altitude):
      - Atomic Oxygen [OI] 557.7 nm luminous green main curtain
      - Atomic Oxygen [OI] 630.0 nm crimson-magenta upper streamers
      - Ionized Nitrogen N2+ 427.8 nm violet bottom fringe
    """
    r = p.norm()
    alt = (r - R_AUR_BOT) / (R_AUR_TOP - R_AUR_BOT)
    em = ti.math.vec3(0.0)
    if 0.0 < alt < 1.0:
        dir_p = p / r
        # Spherical coordinates around the polar auroral oval
        lon = ti.atan2(dir_p.x, dir_p.z)
        lat = ti.asin(ti.math.clamp(dir_p.y, -1.0, 1.0))

        # Curtain ribbons snake across the visible curved planetary horizon (lat ~ 0.85..1.18!)
        wave1 = 0.085 * ti.sin(lon * 3.5 + t_anim * 1.1) + 0.042 * ti.sin(lon * 7.5 - t_anim * 1.65)
        wave2 = 0.028 * ti.cos(lon * 13.0 + t_anim * 2.2)
        ribbon_lat1 = 0.96 + wave1 + wave2
        ribbon_lat2 = 1.09 - 0.065 * ti.cos(lon * 5.0 - t_anim * 1.25) + 0.028 * ti.sin(lon * 11.0 + t_anim * 1.8)

        d1 = ti.abs(lat - ribbon_lat1)
        d2 = ti.abs(lat - ribbon_lat2)

        # Crisp luminous folded magnetic sheets!
        sheet1 = ti.exp(-d1 * d1 * 950.0)
        sheet2 = 0.78 * ti.exp(-d2 * d2 * 780.0)
        sheet = sheet1 + sheet2

        # Fine vertical geomagnetic field-aligned ray striations (dancing curtain pillars!)
        striations = 0.35 + 0.65 * fbm2(ti.math.vec2(lon * 24.0 + t_anim * 0.55, lat * 10.0 - t_anim * 0.25))
        striations = ti.pow(striations, 1.55)

        # Wide longitude visibility sweeping gracefully across the entire night horizon!
        lon_mask = ti.exp(-ti.pow((lon - 0.12) / 1.45, 2.0))

        # Vertical emission spectroscopy profile (exact altitude stratification of real Earth aurora!):
        # 1) 427.8nm N2+ electric violet fringe concentrated sharply at bottom edge
        p_violet = ti.exp(-ti.pow((alt - 0.07) / 0.055, 2.0)) * 1.4
        # 2) 557.7nm [OI] brilliant emerald-green main ribbon
        p_green = ti.exp(-ti.pow((alt - 0.28) / 0.22, 2.0)) * 3.4
        # 3) 630.0nm [OI] tall diffuse crimson-magenta upper streamers
        p_red = ti.exp(-ti.pow((alt - 0.66) / 0.25, 2.0)) * 2.1

        col_v = ti.math.vec3(0.55, 0.16, 1.00) * p_violet
        col_g = ti.math.vec3(0.06, 1.00, 0.44) * p_green
        col_r = ti.math.vec3(1.00, 0.12, 0.38) * p_red

        em = (col_v + col_g + col_r) * sheet * striations * lon_mask * 2.65
    return ti.math.vec4(em.x, em.y, em.z, 1.0)


@ti.func
def render_pixel_orbital(u: ti.f32, v: ti.f32, mode: ti.i32, t_anim: ti.f32) -> ti.math.vec3:
    # Wide-Angle Space-Station / Orbital Vista looking tangentially over the curved horizon & sweeping planetary rings!
    cam_ang = 0.08 * ti.sin(t_anim * 0.5)
    ro = ti.math.vec3(0.32 * ti.sin(cam_ang), 0.72, 1.48 * ti.cos(cam_ang))
    target = ti.math.vec3(0.05, 0.96, 0.0)
    fwd = (target - ro).normalized()
    right = fwd.cross(ti.math.vec3(0.18, 0.98, 0.0)).normalized()
    up = right.cross(fwd).normalized()

    fov = 0.58
    aspect = 1.6
    rd = (fwd + right * (u * aspect * fov) + up * (v * fov)).normalized()

    # Sun positioned just behind the left planetary limb -> glorious twilight terminator & brilliantly backlit rings!
    sun_dir = ti.math.vec3(-0.76, 0.22, -0.61).normalized()

    # Background starfield + distant solar corona flare near limb
    col = starfield(rd)
    cos_sun = ti.max(0.0, rd.dot(sun_dir))
    col += ti.math.vec3(1.0, 0.82, 0.55) * ti.pow(cos_sun, 420.0) * 6.0
    col += ti.math.vec3(0.45, 0.62, 1.0) * ti.pow(cos_sun, 24.0) * 0.22

    # Intersect planet solid sphere
    t_pl = ray_sphere(ro, rd, R_PLANET)
    hit_planet = (t_pl.x > 0.0)
    t_max = t_pl.x if hit_planet else 12.0

    # 1) Giant Tilted Saturnian Ice Rings sweeping dramatically diagonally across the starry orbital sky!
    ring_n = ti.math.vec3(0.36, 0.44, 0.82).normalized()
    ring_u = ring_n.cross(ti.math.vec3(0.0, 1.0, 0.0)).normalized()
    ring_v = ring_n.cross(ring_u).normalized()
    t_ring = -1.0
    denom = rd.dot(ring_n)
    if ti.abs(denom) > 1e-5:
        tr = -ro.dot(ring_n) / denom
        if tr > 0.0:
            t_ring = tr

    if mode == 3 and t_ring > 0.0 and (not hit_planet):
        pr = ro + rd * t_ring
        p_local = ti.math.vec3(pr.dot(ring_u), 0.0, pr.dot(ring_v))
        # Pass world-space ring point pr for EXACT world-space planet umbral shadow!
        rs = sample_rings(p_local, ti.math.vec3(sun_dir.dot(ring_u), sun_dir.dot(ring_n), sun_dir.dot(ring_v)))
        mie_r = 0.82 + 0.55 * ti.pow(cos_sun, 3.0)
        col = col * (1.0 - rs.w) + ti.math.vec3(rs.x, rs.y, rs.z) * rs.w * mie_r

    # 2) Planetary Surface Shading (Ocean specular, Swirling Clouds, Golden Terminator, Warm City Night-Lights & Aurora Bounce!)
    if hit_planet:
        p = ro + rd * t_pl.x
        n = p.normalized()
        ndotl = n.dot(sun_dir)
        lon = ti.atan2(n.x, n.z)
        lat = ti.asin(ti.math.clamp(n.y, -1.0, 1.0))

        if mode == 0:
            # Airless lunar-like baseline planet
            albedo = 0.16 + 0.08 * fbm2(ti.math.vec2(lon * 6.0, lat * 6.0))
            col = ti.math.vec3(albedo) * ti.max(0.0, ndotl)
        else:
            # Rich planetary cloud swirls + deep ocean + continents
            uv_c = ti.math.vec2(lon * 4.2 + t_anim * 0.015, lat * 4.2)
            cont = fbm2(uv_c * 1.15)
            clouds = ti.math.clamp((fbm2(uv_c * 2.6 + ti.math.vec2(fbm2(uv_c * 4.0) * 0.85, 0.0)) - 0.44) * 2.6, 0.0, 1.0)
            is_land = ti.math.clamp((cont - 0.50) * 14.0, 0.0, 1.0)

            ocean_c = ti.math.vec3(0.018, 0.055, 0.14)
            land_c = ti.math.vec3(0.08, 0.10, 0.075)
            surf = ocean_c * (1.0 - is_land) + land_c * is_land
            surf = surf * (1.0 - clouds * 0.85) + ti.math.vec3(0.88, 0.91, 0.96) * (clouds * 0.85)

            # Warm sunlit twilight terminator gradient (blue day -> crimson sunset -> midnight)
            day_w = ti.math.clamp((ndotl + 0.06) / 0.25, 0.0, 1.0)
            twilight = ti.exp(-ti.pow((ndotl + 0.02) / 0.10, 2.0))
            sun_c = ti.math.vec3(1.0, 0.96, 0.90) * ti.max(0.0, ndotl) + ti.math.vec3(1.0, 0.34, 0.12) * twilight * 0.42
            col = surf * sun_c

            # Sparkling Golden-Amber Night-Side City Clusters on land where ndotl < 0!
            night_w = ti.math.clamp((-ndotl - 0.02) / 0.18, 0.0, 1.0)
            city_n = fbm2(ti.math.vec2(lon * 24.0, lat * 24.0))
            city_spark = ti.pow(ti.max(0.0, city_n - 0.56) / 0.44, 2.6)
            cities = ti.math.vec3(1.0, 0.68, 0.26) * city_spark * is_land * (1.0 - clouds * 0.72) * night_w * 2.4
            col += cities

            # Subtle emerald-green auroral airglow reflected onto the night cloud tops near the polar oval!
            if mode >= 2:
                aur_lat_glow = ti.exp(-ti.pow((lat - 0.96) / 0.22, 2.0))
                col += ti.math.vec3(0.04, 0.28, 0.12) * (0.28 + 0.72 * clouds) * aur_lat_glow * night_w * 0.85

    # 3) Curved Rayleigh-Mie Atmospheric Limb & Ozone Twilight Band (Modes 1, 2, 3)
    if mode >= 1:
        t_at = ray_sphere(ro, rd, R_ATMO)
        if t_at.y > 0.0:
            ta0 = ti.max(0.0, t_at.x)
            ta1 = ti.min(t_at.y, t_max)
            if ta1 > ta0:
                N_AT = 24
                ds = (ta1 - ta0) / N_AT
                beta_r = ti.math.vec3(0.24, 0.58, 1.35) * 8.5
                beta_m = ti.math.vec3(1.0, 0.85, 0.70) * 2.2
                # Rayleigh & Mie phase functions
                ph_r = 0.75 * (1.0 + cos_sun * cos_sun)
                g_m = 0.76
                ph_m = (1.0 - g_m * g_m) / (4.0 * 3.14159 * ti.pow(1.0 + g_m * g_m - 2.0 * g_m * cos_sun, 1.5))

                atmo_col = ti.math.vec3(0.0)
                od_view = 0.0
                for s in range(N_AT):
                    ts = ta0 + (s + 0.5) * ds
                    ps = ro + rd * ts
                    h_norm = ti.max(0.0, (ps.norm() - R_PLANET) / (R_ATMO - R_PLANET))
                    rho_r = ti.exp(-h_norm * 6.5)
                    rho_m = ti.exp(-h_norm * 14.0)
                    od_view += rho_r * ds

                    # Sun visibility + reddening across terminator!
                    n_s = ps.normalized()
                    mu_s = n_s.dot(sun_dir)
                    # Smooth grazing atmospheric twilight illumination
                    sun_vis = ti.math.clamp((mu_s + 0.22) / 0.38, 0.0, 1.0)
                    # Long path through ozone & Rayleigh reddens sunlight near terminator
                    opt_sun = ti.exp(-ti.max(0.0, mu_s + 0.12) * 3.8) * 1.8
                    trans_sun = ti.exp(-(beta_r * 0.18 + ti.math.vec3(0.18, 0.32, 0.05)) * opt_sun)

                    # Subtle nocturnal green airglow band at 90 km (real ISS photograph signature!)
                    airglow = ti.math.vec3(0.04, 0.16, 0.08) * ti.exp(-ti.pow((h_norm - 0.52) / 0.12, 2.0)) * 0.16

                    scat = (beta_r * rho_r * ph_r * 0.26 + beta_m * rho_m * ti.min(ph_m, 4.5) * 0.18) * sun_vis * trans_sun
                    atmo_col += (scat + airglow) * ti.exp(-od_view * 1.4) * ds

                col = col * ti.exp(-od_view * 1.1) + atmo_col * 1.55

    # 4) 3D Volumetric Magnetospheric Aurora Borealis Curtains (Modes 2 & 3)
    if mode >= 2:
        t_au = ray_sphere(ro, rd, R_AUR_TOP)
        if t_au.y > 0.0:
            tu0 = ti.max(0.0, t_au.x)
            tu1 = ti.min(t_au.y, t_max)
            if tu1 > tu0:
                N_AU = 44
                dsa = (tu1 - tu0) / N_AU
                aur_acc = ti.math.vec3(0.0)
                for k in range(N_AU):
                    tk = tu0 + (k + 0.5) * dsa
                    pk = ro + rd * tk
                    ea = sample_aurora_density(pk, t_anim)
                    aur_acc += ti.math.vec3(ea.x, ea.y, ea.z) * dsa * 3.6
                col += aur_acc

    # 5) Front Saturnian Rings IN FRONT of planet (Mode 3)
    if mode == 3 and t_ring > 0.0 and t_ring < t_max:
        pr = ro + rd * t_ring
        p_local = ti.math.vec3(pr.dot(ring_u), 0.0, pr.dot(ring_v))
        rs = sample_rings(p_local, ti.math.vec3(sun_dir.dot(ring_u), sun_dir.dot(ring_n), sun_dir.dot(ring_v)))
        mie_r = 0.82 + 0.55 * ti.pow(cos_sun, 3.0)
        col = col * (1.0 - rs.w) + ti.math.vec3(rs.x, rs.y, rs.z) * rs.w * mie_r

    # ACES Filmic Tone Mapping
    col *= 1.15
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14)
    return ti.pow(ti.math.clamp(col, 0.0, 1.0), 1.0 / 2.2)


@ti.kernel
def render_still(mode: ti.i32, t_anim: ti.f32):
    for j, i in img_f:
        acc = ti.math.vec3(0.0)
        for sy in ti.static(range(2)):
            for sx in ti.static(range(2)):
                u = ((i + (sx + 0.5) * 0.5) / W) * 2.0 - 1.0
                v = 1.0 - ((j + (sy + 0.5) * 0.5) / H) * 2.0
                acc += render_pixel_orbital(u, v, mode, t_anim)
        img_f[j, i] = acc * 0.25


@ti.kernel
def render_video_frame(t_anim: ti.f32):
    for j, i in vid_f:
        acc = ti.math.vec3(0.0)
        for sy in ti.static(range(2)):
            for sx in ti.static(range(2)):
                u = ((i + (sx + 0.5) * 0.5) / W_VID) * 2.0 - 1.0
                v = 1.0 - ((j + (sy + 0.5) * 0.5) / H_VID) * 2.0
                acc += render_pixel_orbital(u, v, 3, t_anim)
        vid_f[j, i] = acc * 0.25


def main():
    t0 = time.time()
    configs = [
        (0, "s20_v1_vacuum.png",   "A. Airless Vacuum Planet Horizon (No Rayleigh Limb / No Aurora / No Rings)"),
        (1, "s20_v1_limb.png",     "B. Curved Rayleigh-Mie Atmospheric Limb + Ozone Twilight + Night City Lights"),
        (2, "s20_v1_aurora.png",   "C. Full 3D Aurora Borealis Curtains (557.7nm [OI] + 630.0nm + 427.8nm N2+)"),
        (3, "s20_v1_saturn.png",   "D. Grand Finale — Backlit Saturnian Ice Rings + Cassini Gap + Umbra + Aurora"),
    ]

    imgs = []
    for mode, fname, lbl in configs:
        ts = time.time()
        render_still(mode, 1.45)
        ti.sync()
        arr = (np.clip(img_f.to_numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
        im = Image.fromarray(arr)
        im.save(OUT_DIR / fname, optimize=True)
        imgs.append((im, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (6, 8, 14))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #20 (Orbital Astrophysics) — Atmospheric Limb, 3D Aurora & Saturnian Rings (Taichi CUDA)", fill=(236, 244, 252), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(12, 18, 30))
        draw.text((x + 12, y + 12), lbl, fill=(224, 238, 250), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(42, 64, 96), width=2)

    plate = OUT_DIR / "study20_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[OK] {plate}")

    # 120-frame silky orbital aurora + ring drift MP4 animation!
    tv = time.time()
    mp4_path = OUT_DIR / "study20_aurora_orbit.mp4"
    writer = imageio.get_writer(str(mp4_path), fps=30, codec="libx264", quality=8)
    for f in range(120):
        t_anim = f * (2.0 * math.pi / 120.0) * 1.5
        render_video_frame(t_anim)
        ti.sync()
        frame = (np.clip(vid_f.to_numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
        writer.append_data(frame)
    writer.close()
    print(f"[DONE] Study #20 MP4 (120f in {time.time()-tv:.2f}s) | Total: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
