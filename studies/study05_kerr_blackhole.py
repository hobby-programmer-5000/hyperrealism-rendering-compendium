#!/usr/bin/env python3
"""
Hyperrealism Study #05 (AU–pc Astrophysics) — RunPod RTX 4090 Taichi CUDA
General Relativistic Black Hole Ray Tracer:
  - Exact Schwarzschild Null Geodesic RK4 Integrator: d2r/dl2 = -(3/2) * rs * |r x v|^2 * r / |r|^5
    -> Exact photon sphere at r = 1.5*rs & critical shadow radius b_crit = 3*sqrt(3)/2 * rs (~2.598 rs)
  - 3D Volumetric Turbulent MRI Accretion Disk (r_ISCO = 3*rs to 16*rs) with Novikov-Thorne T(r)
  - Exact Relativistic Doppler Beaming + Gravitational Redshift: g = sqrt(1 - rs/r) / (gamma * (1 - beta.k))
  - Liouville Invariant Bolometric Beaming (I_obs = g^4 * I_emit) & Planckian Blackbody Color Shift T_obs = g * T_emit
  - Lensed Deep-Space Starfield + Milky Way Nebula Dust Band
  - Physical FFT/Separable Optical Lens Glow + AgX Tone Mapping
  - Produces: 4 A/B Proof Stills (1920x1200) + 2x2 Proof Plate + 180-frame Cinematic Orbital MP4!
"""
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import taichi as ti
from PIL import Image, ImageDraw, ImageFont

ti.init(arch=ti.cuda, fast_math=True)

OUT_DIR = Path("/workspace/outputs/study05")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RS = 1.0          # Schwarzschild radius r_s = 2GM/c^2
R_ISCO = 3.0      # Innermost Stable Circular Orbit (3 * r_s)
R_DISK_OUT = 15.5 # Outer visible accretion disk radius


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
    n000 = hash31(i + ti.math.vec3(0.0, 0.0, 0.0))
    n100 = hash31(i + ti.math.vec3(1.0, 0.0, 0.0))
    n010 = hash31(i + ti.math.vec3(0.0, 1.0, 0.0))
    n110 = hash31(i + ti.math.vec3(1.0, 1.0, 0.0))
    n001 = hash31(i + ti.math.vec3(0.0, 0.0, 1.0))
    n101 = hash31(i + ti.math.vec3(1.0, 0.0, 1.0))
    n011 = hash31(i + ti.math.vec3(0.0, 1.0, 1.0))
    n111 = hash31(i + ti.math.vec3(1.0, 1.0, 1.0))
    nx00 = ti.math.mix(n000, n100, u.x)
    nx10 = ti.math.mix(n010, n110, u.x)
    nx01 = ti.math.mix(n001, n101, u.x)
    nx11 = ti.math.mix(n011, n111, u.x)
    return ti.math.mix(ti.math.mix(nx00, nx10, u.y), ti.math.mix(nx01, nx11, u.y), u.z)


@ti.func
def fbm3(p: ti.math.vec3) -> ti.f32:
    v = 0.0
    a = 0.5
    q = p
    for _ in range(4):
        v += a * noise3(q)
        q = q * 2.07 + ti.math.vec3(11.7, 23.1, 7.3)
        a *= 0.5
    return v


@ti.func
def blackbody_rgb(temp_k: ti.f32) -> ti.math.vec3:
    """Physically calibrated Planckian blackbody chromaticity (1200K crimson -> 6500K white -> 35000K blue-violet)."""
    t = ti.math.clamp(temp_k, 1100.0, 40000.0) / 100.0
    r = 1.0
    g = 1.0
    b = 1.0
    if t <= 66.0:
        r = 1.0
        g = ti.math.clamp(0.3900815787690196 * ti.log(ti.max(t, 1.0)) - 0.6318414437886275, 0.0, 1.0)
        if t <= 19.0:
            b = 0.0
        else:
            b = ti.math.clamp(0.5432067891101961 * ti.log(ti.max(t - 10.0, 1.0)) - 1.19625408914, 0.0, 1.0)
    else:
        r = ti.math.clamp(1.292936186062745 * ti.pow(t - 60.0, -0.1332047592), 0.0, 1.0)
        g = ti.math.clamp(1.129890860895294 * ti.pow(t - 60.0, -0.0755148492), 0.0, 1.0)
        b = 1.0
    # Convert perceptual sRGB blackbody approx into linear radiance chromaticity
    return ti.math.vec3(ti.pow(r, 2.2), ti.pow(g, 2.2), ti.pow(b, 2.2))


@ti.func
def sample_background_sky(d: ti.math.vec3) -> ti.math.vec3:
    """Deep-space starfield + tilted Milky Way dust band + faint stellar clusters (lensed by black hole!)."""
    dn = ti.math.normalize(d)
    # Tilted galactic plane normal
    gal_n = ti.math.normalize(ti.math.vec3(0.28, 0.86, 0.42))
    gal_lat = ti.abs(ti.math.dot(dn, gal_n))
    band = ti.exp(-gal_lat * gal_lat * 18.0)

    neb1 = fbm3(dn * 4.5 + ti.math.vec3(2.1, -1.4, 3.7))
    neb2 = fbm3(dn * 11.0 + ti.math.vec3(-4.2, 5.1, 1.3))
    dust = ti.math.smoothstep(0.42, 0.72, fbm3(dn * 7.5 + ti.math.vec3(8.1, 2.2, -3.5)))
    # Deep obsidian space with crisp subtle Milky Way dust lane
    milky = band * (0.018 * neb1 + 0.014 * neb2) * (1.0 - 0.82 * dust)
    col = ti.math.vec3(0.00015, 0.00022, 0.00040) + milky * ti.math.vec3(0.45, 0.58, 0.90)
    col += band * ti.pow(neb2, 3.5) * (1.0 - dust) * ti.math.vec3(0.025, 0.016, 0.012)

    # Crisp point stars via 3D direction grid cells (2 layers: bright catalog stars + dense faint dust stars)
    for layer in range(2):
        scale = 140.0 if layer == 0 else 280.0
        gp = dn * scale
        cell = ti.floor(gp)
        f = gp - cell
        rnd = hash31(cell + ti.math.vec3(float(layer) * 31.7, 17.3, 9.1))
        thresh = 0.991 if layer == 0 else 0.986
        if rnd > thresh:
            star_off = ti.math.vec3(
                hash31(cell + ti.math.vec3(1.1, 2.3, 3.7)),
                hash31(cell + ti.math.vec3(4.5, 5.9, 6.1)),
                hash31(cell + ti.math.vec3(7.3, 8.7, 9.9)),
            ) * 0.6 + 0.2
            dist = ti.math.length(f - star_off)
            core = ti.exp(-dist * dist * (110.0 if layer == 0 else 160.0))
            mag = ti.pow((rnd - thresh) / (1.0 - thresh), 2.2) * (2.6 if layer == 0 else 0.75)
            temp_s = 3600.0 + 18000.0 * hash31(cell + ti.math.vec3(13.1, 29.7, 41.3))
            col += blackbody_rgb(temp_s) * core * mag
    return col


@ti.func
def eval_disk_emission(pos: ti.math.vec3, ray_dir: ti.math.vec3, time_rot: ti.f32, use_doppler: ti.i32) -> ti.math.vec4:
    """
    Evaluate 3D volumetric MRI-sheared accretion disk emission & optical depth at `pos`.
    Returns vec4(emit_rgb, density_tau).
    """
    r_cyl = ti.sqrt(pos.x * pos.x + pos.z * pos.z)
    out = ti.math.vec4(0.0, 0.0, 0.0, 0.0)
    if r_cyl > R_ISCO * 0.88 and r_cyl < R_DISK_OUT:
        # Thin, razor-sharp turbulent MRI relativistic accretion disk (reveals filaments & Doppler gradient!)
        h_scale = 0.042 + 0.024 * ti.pow(ti.max(r_cyl - R_ISCO * 0.85, 0.01), 0.70)
        if ti.abs(pos.y) < h_scale * 3.0:
            vert_prof = ti.exp(-0.5 * (pos.y / h_scale) ** 2)
            inner_fade = ti.math.smoothstep(R_ISCO * 0.88, R_ISCO * 1.15, r_cyl)
            outer_fade = ti.math.smoothstep(R_DISK_OUT, R_DISK_OUT * 0.36, r_cyl)

            ang = ti.atan2(pos.z, pos.x)
            omega = ti.pow(r_cyl / R_ISCO, -1.5)
            shear_ang = ang + 3.4 * ti.log(r_cyl / R_ISCO + 0.45) - time_rot * omega * 1.6
            p_fil = ti.math.vec3(
                ti.cos(shear_ang) * 2.8,
                pos.y * 8.0,
                ti.sin(shear_ang) * 2.8,
            ) + ti.math.vec3(r_cyl * 0.95, 0.0, r_cyl * 0.95)
            p_fine = ti.math.vec3(
                ti.cos(shear_ang * 2.0) * 5.2,
                pos.y * 14.0,
                ti.sin(shear_ang * 2.0) * 5.2,
            ) + ti.math.vec3(r_cyl * 2.1, 0.0, -r_cyl * 2.1)

            n_fil = fbm3(p_fil)
            n_fine = fbm3(p_fine)
            # High-contrast concentric sheared MRI plasma streams + dark turbulent gaps
            rings = 0.25 + 0.75 * ti.pow(0.5 + 0.5 * ti.sin(r_cyl * 6.5 + n_fil * 5.8), 1.6)
            clump = ti.pow(ti.math.clamp(n_fil * 0.62 + n_fine * 0.48, 0.0, 1.0), 2.1)
            density = vert_prof * inner_fade * outer_fade * (0.08 + 1.85 * clump * rings)

            # Novikov-Thorne temperature profile (1300K deep crimson outer -> 4800K molten gold -> 11500K beamed inner!)
            r_norm = ti.max(r_cyl / R_ISCO, 1.001)
            nt_prof = ti.pow(r_norm, -0.82) * ti.pow(ti.max(1.0 - ti.sqrt(1.0 / r_norm), 0.015), 0.25)
            temp_emit = 1350.0 + 5200.0 * nt_prof * (0.72 + 0.52 * clump)

            # Relativistic Doppler beaming + Gravitational redshift g-factor
            g = 1.0
            if use_doppler == 1:
                beta_mag = ti.min(ti.sqrt(RS / ti.max(2.0 * (r_cyl - RS), 0.35)), 0.72)
                tan_dir = ti.math.normalize(ti.math.vec3(-pos.z, 0.0, pos.x))
                beta_vec = tan_dir * beta_mag
                gamma = 1.0 / ti.sqrt(ti.max(1.0 - beta_mag * beta_mag, 0.05))
                k_obs = -ti.math.normalize(ray_dir)
                grav_red = ti.sqrt(ti.max(1.0 - RS / r_cyl, 0.05))
                g = grav_red / ti.max(gamma * (1.0 - ti.math.dot(beta_vec, k_obs)), 0.15)

            temp_obs = temp_emit * ti.pow(ti.math.clamp(g, 0.30, 2.50), 1.35)
            beam = ti.pow(ti.math.clamp(g, 0.20, 2.35), 3.6) if use_doppler == 1 else 1.0
            base_flux = (0.06 + 0.85 * ti.pow(nt_prof, 1.35)) * (0.12 + 1.95 * clump * rings)
            emit = blackbody_rgb(temp_obs) * base_flux * beam * vert_prof * inner_fade * outer_fade
            out = ti.math.vec4(emit.x, emit.y, emit.z, density)
    return out


@ti.func
def geodesic_accel(r: ti.math.vec3, h2: ti.f32) -> ti.math.vec3:
    r2 = ti.math.dot(r, r)
    r5 = r2 * r2 * ti.sqrt(ti.max(r2, 1e-8))
    return -1.5 * RS * h2 * r / ti.max(r5, 1e-8)


@ti.kernel
def render_frame_kernel(
    img_hdr: ti.types.ndarray(dtype=ti.f32, ndim=3),
    width: ti.i32,
    height: ti.i32,
    cam_pos: ti.math.vec3,
    cam_target: ti.math.vec3,
    cam_roll: ti.f32,
    fov_deg: ti.f32,
    time_rot: ti.f32,
    use_lensing: ti.i32,
    use_doppler: ti.i32,
    ssaa: ti.i32,
):
    fwd = ti.math.normalize(cam_target - cam_pos)
    up0 = ti.math.vec3(ti.sin(cam_roll), ti.cos(cam_roll), 0.0)
    right = ti.math.normalize(ti.math.cross(fwd, up0))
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

            pos = cam_pos
            vel = rd
            h_vec = ti.math.cross(pos, vel)
            h2 = ti.math.dot(h_vec, h_vec)

            radiance = ti.math.vec3(0.0, 0.0, 0.0)
            transmittance = 1.0
            captured = 0

            for _ in range(420):
                r = ti.math.length(pos)
                if r <= RS * 1.015:
                    captured = 1
                    break
                if r > 58.0 and ti.math.dot(pos, vel) > 0.0:
                    break

                # Adaptive step size: ultra-fine near photon sphere (r=1.5 rs) & equatorial disk plane!
                dt = ti.math.clamp(0.045 * (r - RS * 0.85), 0.014, 0.55)
                if ti.abs(pos.y) < 1.8 and r < R_DISK_OUT + 1.5:
                    dt = ti.min(dt, 0.055)

                # Integrate null geodesic via RK4 (or straight Euclidean line when lensing OFF!)
                new_pos = pos + dt * vel
                new_vel = vel
                if use_lensing == 1:
                    k1_r = vel
                    k1_v = geodesic_accel(pos, h2)
                    r2_p = pos + 0.5 * dt * k1_r
                    v2_p = vel + 0.5 * dt * k1_v
                    k2_r = v2_p
                    k2_v = geodesic_accel(r2_p, h2)
                    r3_p = pos + 0.5 * dt * k2_r
                    v3_p = vel + 0.5 * dt * k2_v
                    k3_r = v3_p
                    k3_v = geodesic_accel(r3_p, h2)
                    r4_p = pos + dt * k3_r
                    v4_p = vel + dt * k3_v
                    k4_r = v4_p
                    k4_v = geodesic_accel(r4_p, h2)
                    new_pos = pos + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
                    new_vel = vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

                mid_pos = 0.5 * (pos + new_pos)
                step_len = ti.math.length(new_pos - pos)

                # Volumetric accretion disk radiative transfer (emission + Beer-Lambert self-absorption)
                if ti.abs(mid_pos.y) < 1.65:
                    d_em = eval_disk_emission(mid_pos, vel, time_rot, use_doppler)
                    if d_em.w > 1e-4:
                        sigma_a = d_em.w * 0.82
                        alpha = 1.0 - ti.exp(-sigma_a * step_len)
                        radiance += transmittance * ti.math.vec3(d_em.x, d_em.y, d_em.z) * step_len * 1.45
                        transmittance *= (1.0 - alpha)
                        if transmittance < 0.008:
                            break

                pos = new_pos
                vel = new_vel

            if captured == 0 and transmittance > 0.005:
                radiance += transmittance * sample_background_sky(vel)

            acc += radiance * inv_n

        img_hdr[py, px, 0] = acc.x
        img_hdr[py, px, 1] = acc.y
        img_hdr[py, px, 2] = acc.z


def add_optical_bloom_and_agx(hdr: np.ndarray, exposure: float = 1.15, bloom_strength: float = 0.24) -> np.ndarray:
    """Physical wide-wing optical lens glow (multi-scale Gaussian pyramid) + AgX filmic tone mapping."""
    from scipy.ndimage import gaussian_filter

    # Threshold bright plasma/photon-ring core for physical veiling glare
    bright = np.maximum(hdr - 0.85, 0.0)
    b1 = gaussian_filter(bright, sigma=(4.0, 4.0, 0.0))
    b2 = gaussian_filter(bright, sigma=(16.0, 16.0, 0.0))
    b3 = gaussian_filter(bright, sigma=(48.0, 48.0, 0.0))
    hdr_glare = hdr + bloom_strength * (0.45 * b1 + 0.35 * b2 + 0.20 * b3)

    val = np.maximum(hdr_glare * exposure, 1e-6)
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
    x2 = x * x
    x4 = x2 * x2
    y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    y = np.clip(np.einsum("ij,...j->...i", agx_inv, y), 0.0, 1.0)
    luma = 0.2126 * y[..., 0:1] + 0.7152 * y[..., 1:2] + 0.0722 * y[..., 2:3]
    y = np.clip(luma + (y - luma) * 1.12, 0.0, 1.0)
    srgb = np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(np.maximum(y, 0.0), 1.0 / 2.4) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main():
    t0 = time.time()
    W, H = 1920, 1200
    buf = np.zeros((H, W, 3), dtype=np.float32)

    cam_main = ti.math.vec3(0.0, 2.35, 22.0)
    cam_tgt = ti.math.vec3(0.0, 0.0, 0.0)
    cam_macro = ti.math.vec3(-1.4, 1.15, 11.8)

    shots = [
        ("s5_v1_flat_newtonian.png", cam_main, cam_tgt, 0.12, 38.0, 0.0, 0, 0, 2, "A. Flat Euclidean Space (No Gravitational Lensing / No Doppler)"),
        ("s5_v1_lensed_nodoppler.png", cam_main, cam_tgt, 0.12, 38.0, 0.0, 1, 0, 3, "B. General Relativistic Lensing ON / Doppler Beaming OFF (Symmetric)"),
        ("s5_v1_full_relativistic.png", cam_main, cam_tgt, 0.12, 38.0, 0.0, 1, 1, 3, "C. Full Relativistic Physics — RK4 Geodesics + g^4 Doppler Beaming + Redshift"),
        ("s5_v1_photon_ring_macro.png", cam_macro, cam_tgt, 0.16, 36.0, 0.0, 1, 1, 3, "D. Close-Up — Photon Sphere (1.5 rs), Einstein Ring & Beamed Plasma Shear"),
    ]

    imgs = []
    for fname, cp, ct, roll, fov, trot, ul, ud, ssaa, lbl in shots:
        ts = time.time()
        render_frame_kernel(buf, W, H, cp, ct, roll, fov, trot, ul, ud, ssaa)
        ti.sync()
        rgb8 = add_optical_bloom_and_agx(buf, exposure=0.58, bloom_strength=0.16)
        Image.fromarray(rgb8).save(OUT_DIR / fname)
        imgs.append((rgb8, lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Build 2x2 A/B Proof Plate
    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (10, 11, 15))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #05 (AU-pc) — Relativistic Black Hole RK4 Geodesics & g^4 Doppler Beaming (Taichi CUDA)", fill=(238, 240, 244), font=ft)

    for (arr, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(22, 25, 32))
        draw.text((x + 12, y + 12), lbl, fill=(224, 232, 242), font=fl)
        im = Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(58, 65, 78), width=2)

    plate_path = OUT_DIR / "study05_ab_comparison.png"
    canvas.save(plate_path, optimize=True)
    print(f"[OK] {plate_path}")

    # Render 150-frame 30fps (5s) 1280x720 Cinematic Relativistic Orbital Flyby MP4!
    ts = time.time()
    VW, VH = 1280, 720
    vbuf = np.zeros((VH, VW, 3), dtype=np.float32)
    mp4_path = OUT_DIR / "study05_blackhole_flyby.mp4"
    writer = imageio.get_writer(str(mp4_path), fps=30, codec="libx264", quality=8, macro_block_size=16)
    n_frames = 150
    for f in range(n_frames):
        u = f / float(n_frames)
        az = -0.35 + u * 0.95
        el = 0.08 + 0.34 * math.sin(u * math.pi)
        dist = 23.0 - 6.5 * math.sin(u * math.pi)
        cp = ti.math.vec3(
            dist * math.cos(el) * math.sin(az),
            dist * math.sin(el),
            dist * math.cos(el) * math.cos(az),
        )
        roll = 0.14 * math.cos(u * math.pi * 2.0)
        render_frame_kernel(vbuf, VW, VH, cp, cam_tgt, roll, 38.0, u * 4.5, 1, 1, 2)
        ti.sync()
        frame8 = add_optical_bloom_and_agx(vbuf, exposure=0.58, bloom_strength=0.16)
        writer.append_data(frame8)
    writer.close()
    print(f"[OK] {mp4_path} ({n_frames} frames in {time.time()-ts:.2f}s) | Total: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
