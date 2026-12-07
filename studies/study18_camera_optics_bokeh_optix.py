#!/usr/bin/env python3
"""
Hyperrealism Study #18 (cm-m Camera, Lens Optics & Sensor Physics) — RunPod RTX 4090 Blender 4.2 Cycles OPTIX
Master Study Guide Pillar 2: Circle of Confusion (CoC), Heptagonal vs Anamorphic 2x Oval Bokeh,
Lateral Chromatic Aberration, AgX Filmic Roll-Off, Film Halation & Heteroscedastic Poisson Photon Shot Noise!
  - Nocturnal tabletop optical bench: precision glass crystal sphere & glowing brass-filament Edison lantern at focal plane,
    foreground glossy ceramic cup & gold beads, background 48-orb nocturnal bokeh city/cafe array + orbiting sparks!
  - 4 Scientific A/B Regimes (256 spp OptiX + OIDN):
    A. Sterile Pinhole CG Camera (f/inf Deep Focus + Naive Standard sRGB Clipping — Zero CoC, Clipped White Highlights)
    B. Cinema Spherical Prime (85mm f/1.2 + 7-Blade Heptagonal Bokeh + AgX Punchy Filmic Roll-Off)
    C. Anamorphic 2.0x Cinema Lens (Vertical Oval Bokeh + Optical Cat's-Eye Vignetting + Lateral R/B Chromatic Aberration)
    D. Full Film/CMOS Sensor Physics (85mm f/1.2 + Kodak Red-Orange Halation + True Poisson Photon Shot Noise sigma=sqrt(N))
"""
import math
import random
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont


def gaussian_blur_2d(arr: np.ndarray, sigma_y: float, sigma_x: float) -> np.ndarray:
    """Fast pure-NumPy separable 2D Gaussian blur (zero scipy dependency inside Blender Python)."""
    def blur_axis(a, sigma, axis):
        if sigma <= 0.1:
            return a
        rad = max(1, int(math.ceil(3.0 * sigma)))
        x = np.arange(-rad, rad + 1, dtype=np.float32)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        k /= k.sum()
        if axis == 1:
            pad_w = ((0, 0), (rad, rad)) if a.ndim == 2 else ((0, 0), (rad, rad), (0, 0))
            ap = np.pad(a, pad_w, mode="edge")
            out = np.zeros_like(a)
            for idx, w in enumerate(k):
                out += w * ap[:, idx:idx + a.shape[1]]
            return out
        else:
            pad_w = ((rad, rad), (0, 0)) if a.ndim == 2 else ((rad, rad), (0, 0), (0, 0))
            ap = np.pad(a, pad_w, mode="edge")
            out = np.zeros_like(a)
            for idx, w in enumerate(k):
                out += w * ap[idx:idx + a.shape[0], :]
            return out
    return blur_axis(blur_axis(arr, sigma_x, 1), sigma_y, 0)

OUT_DIR = Path("/workspace/outputs/study18")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_optical_bench_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 256
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 12
    scene.cycles.transmission_bounces = 10

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"

    # Deep nocturnal twilight world
    world = bpy.data.worlds.new("NightStudio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.008, 0.012, 0.022, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.35

    # Dark oiled walnut tabletop catching reflections of the Edison filament & bokeh lights!
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0, 1.5, 0))
    table = bpy.context.active_object
    mt = bpy.data.materials.new("WalnutTable")
    mt.use_nodes = True
    nt = mt.node_tree
    bsdf_t = nt.nodes["Principled BSDF"]
    bsdf_t.inputs["Base Color"].default_value = (0.045, 0.028, 0.018, 1.0)
    bsdf_t.inputs["Roughness"].default_value = 0.22
    bsdf_t.inputs["Coat Weight"].default_value = 0.55
    bsdf_t.inputs["Coat Roughness"].default_value = 0.08
    nw = nt.nodes.new("ShaderNodeTexNoise"); nw.inputs["Scale"].default_value = 18.0; nw.inputs["Detail"].default_value = 8.0
    bw = nt.nodes.new("ShaderNodeBump"); bw.inputs["Strength"].default_value = 0.06
    nt.links.new(nw.outputs["Fac"], bw.inputs["Height"])
    nt.links.new(bw.outputs["Normal"], bsdf_t.inputs["Normal"])
    table.data.materials.append(mt)

    # HERO SUBJECT AT FOCAL PLANE (y = 0.0): Vintage Brass & Glass Edison Filament Lantern + Crystal Lens Sphere!
    # 1) Brushed Brass Base
    bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=0.22, depth=0.14, location=(-0.18, 0.0, 0.07))
    base = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    m_brass = bpy.data.materials.new("BrushedBrass")
    m_brass.use_nodes = True
    bb = m_brass.node_tree.nodes["Principled BSDF"]
    bb.inputs["Base Color"].default_value = (0.82, 0.58, 0.22, 1.0)
    bb.inputs["Metallic"].default_value = 1.0
    bb.inputs["Roughness"].default_value = 0.22
    base.data.materials.append(m_brass)

    # Brass collar ring + cap
    bpy.ops.mesh.primitive_torus_add(major_radius=0.16, minor_radius=0.025, location=(-0.18, 0.0, 0.145))
    bpy.ops.object.shade_smooth(); bpy.context.active_object.data.materials.append(m_brass)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.12, minor_radius=0.018, location=(-0.18, 0.0, 0.62))
    bpy.ops.object.shade_smooth(); bpy.context.active_object.data.materials.append(m_brass)

    # 2) Clear Hand-Blown Glass Bulb Dome
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.19, location=(-0.18, 0.0, 0.39))
    bulb = bpy.context.active_object
    bulb.scale = (0.95, 0.95, 1.28)
    bpy.ops.object.shade_smooth()
    mod_s = bulb.modifiers.new("Solidify", "SOLIDIFY"); mod_s.thickness = 0.008
    m_glass = bpy.data.materials.new("ClearLensGlass")
    m_glass.use_nodes = True
    ntg = m_glass.node_tree; ntg.nodes.clear()
    og = ntg.nodes.new("ShaderNodeOutputMaterial")
    gg = ntg.nodes.new("ShaderNodeBsdfGlass")
    gg.inputs["Color"].default_value = (0.99, 0.98, 0.96, 1.0)
    gg.inputs["Roughness"].default_value = 0.015
    gg.inputs["IOR"].default_value = 1.52
    ntg.links.new(gg.outputs["BSDF"], og.inputs["Surface"])
    bulb.data.materials.append(m_glass)

    # 3) Glowing Tungsten Helix Filament inside the Bulb (ultra-high HDR emission to test AgX roll-off & Halation!)
    m_fil = bpy.data.materials.new("TungstenFilament")
    m_fil.use_nodes = True
    ntf = m_fil.node_tree; ntf.nodes.clear()
    of = ntf.nodes.new("ShaderNodeOutputMaterial")
    ef = ntf.nodes.new("ShaderNodeEmission")
    ef.inputs["Color"].default_value = (1.0, 0.48, 0.12, 1.0)
    ef.inputs["Strength"].default_value = 85.0
    ntf.links.new(ef.outputs["Emission"], of.inputs["Surface"])

    # Spiral filament curves built as glowing micro-tubes
    for k in range(42):
        t = k / 41.0
        ang = t * 6.0 * math.pi
        rad = 0.038 + 0.014 * math.sin(t * math.pi)
        fx = -0.18 + rad * math.cos(ang)
        fy = rad * math.sin(ang)
        fz = 0.24 + t * 0.28
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.007, location=(fx, fy, fz))
        bpy.context.active_object.data.materials.append(m_fil)

    # 4) Precision Solid Optical Crown-Glass Lens Sphere beside lantern (at focal plane y=-0.05!)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.16, location=(0.24, -0.05, 0.16))
    orb = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    orb.data.materials.append(m_glass)

    # Brass lens ring cradle under the crystal sphere
    bpy.ops.mesh.primitive_torus_add(major_radius=0.11, minor_radius=0.018, location=(0.24, -0.05, 0.018))
    bpy.ops.object.shade_smooth(); bpy.context.active_object.data.materials.append(m_brass)

    # FOREGROUND OUT-OF-FOCUS ELEMENTS (y = -0.95..-1.25 -> creates lush foreground bokeh!)
    m_fg_gold = bpy.data.materials.new("ForegroundGold")
    m_fg_gold.use_nodes = True
    fgb = m_fg_gold.node_tree.nodes["Principled BSDF"]
    fgb.inputs["Base Color"].default_value = (0.95, 0.72, 0.28, 1.0)
    fgb.inputs["Metallic"].default_value = 1.0
    fgb.inputs["Roughness"].default_value = 0.08
    for pos, r in [((-0.52, -0.88, 0.04), 0.04), ((0.48, -0.92, 0.035), 0.035), ((0.64, -1.05, 0.05), 0.05)]:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=r, location=pos)
        bpy.ops.object.shade_smooth(); bpy.context.active_object.data.materials.append(m_fg_gold)

    # BACKGROUND 52-ORB NOCTURNAL BOKEH LIGHT ARRAY (y = +2.6..+7.5 -> tests CoC, Heptagonal vs Anamorphic 2x Oval Bokeh!)
    rng = random.Random(2026)
    palette = [
        (1.0, 0.56, 0.14),   # Warm sodium amber streetlamp
        (1.0, 0.20, 0.18),   # Ruby brake-light crimson
        (0.14, 0.82, 1.0),   # Cyan Tokyo neon sign
        (1.0, 0.86, 0.55),   # Warm café tungsten fairy bulb
        (0.95, 0.22, 0.78),  # Magenta signage glow
        (0.25, 1.0, 0.62),   # Emerald traffic signal
    ]
    for i in range(52):
        bx = rng.uniform(-3.6, 3.6)
        by = rng.uniform(2.5, 7.2)
        bz = rng.uniform(0.18, 2.35)
        br = rng.uniform(0.032, 0.072)
        col = palette[i % len(palette)]
        strength = rng.uniform(22.0, 68.0)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=br, location=(bx, by, bz))
        sp = bpy.context.active_object
        me = bpy.data.materials.new(f"BokehOrb_{i}")
        me.use_nodes = True
        nte = me.node_tree; nte.nodes.clear()
        oe = nte.nodes.new("ShaderNodeOutputMaterial")
        ee = nte.nodes.new("ShaderNodeEmission")
        ee.inputs["Color"].default_value = (col[0], col[1], col[2], 1.0)
        ee.inputs["Strength"].default_value = strength
        nte.links.new(ee.outputs["Emission"], oe.inputs["Surface"])
        sp.data.materials.append(me)

    # Soft key & cool rim light for hero subject legibility
    def add_area(name, loc, tgt, energy, sx, sy, col):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy; ld.shape = "RECTANGLE"; ld.size = sx; ld.size_y = sy; ld.color = col
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()

    add_area("CoolBlueRim",  (-1.8, 1.2, 1.4), (0.0, 0.0, 0.3), 85.0, 1.2, 1.2, (0.55, 0.78, 1.0))
    add_area("WarmKeyFill",  ( 1.6,-1.4, 1.1), (0.0, 0.0, 0.3), 42.0, 1.0, 1.0, (1.0, 0.84, 0.65))

    # Cinema 85mm Camera focused razor-sharp on the Edison lantern + glass sphere!
    cam_d = bpy.data.cameras.new("CinemaCam")
    cam_d.lens = 85.0
    cam_o = bpy.data.objects.new("CinemaCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.05, -2.05, 0.44))
    focus_pt = Vector((0.02, -0.02, 0.30))
    d = focus_pt - cam_o.location
    cam_o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = d.length
    scene.camera = cam_o

    return scene, cam_d


def apply_optical_post(img_path: Path, out_path: Path, mode: str):
    """Apply physically grounded lens & sensor post-processing (Lateral CA, Vignette, Film Halation, Poisson Shot Noise)."""
    im = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
    H, W, _ = im.shape
    # Approximate linear radiance for physical optical operations
    lin = np.power(np.clip(im, 0.0, 1.0), 2.2)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.5)
    ny = (yy - H * 0.5) / (H * 0.5)
    r2 = nx * nx + ny * ny

    if mode == "anamorphic_ca":
        # Physical Lateral Chromatic Aberration (radial R outward, B inward by ~2.2px at corners)
        shift = 0.0042
        rx = np.clip((nx * (1.0 + shift * r2) * 0.5 + 0.5) * (W - 1), 0, W - 1)
        ry = np.clip((ny * (1.0 + shift * r2) * 0.5 + 0.5) * (H - 1), 0, H - 1)
        bx = np.clip((nx * (1.0 - shift * r2) * 0.5 + 0.5) * (W - 1), 0, W - 1)
        by = np.clip((ny * (1.0 - shift * r2) * 0.5 + 0.5) * (H - 1), 0, H - 1)
        # Bilinear sample R and B channels
        def bilerp(ch, px, py):
            x0 = np.floor(px).astype(np.int32); y0 = np.floor(py).astype(np.int32)
            x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
            fx = px - x0; fy = py - y0
            return ((1 - fx) * (1 - fy) * ch[y0, x0] + fx * (1 - fy) * ch[y0, x1] +
                    (1 - fx) * fy * ch[y1, x0] + fx * fy * ch[y1, x1])
        lin_ca = lin.copy()
        lin_ca[:, :, 0] = bilerp(lin[:, :, 0], rx, ry)
        lin_ca[:, :, 2] = bilerp(lin[:, :, 2], bx, by)

        # Horizontal cyan anamorphic lens flare streak from brightest highlights!
        hi = np.maximum(lin_ca - 0.62, 0.0)
        streak = gaussian_blur_2d(hi, 1.8, 36.0)
        lin_ca[:, :, 0] += streak[:, :, 0] * 0.25
        lin_ca[:, :, 1] += (streak[:, :, 0] + streak[:, :, 1]) * 0.35
        lin_ca[:, :, 2] += (streak[:, :, 0] + streak[:, :, 2]) * 0.72

        # cos^4 optical barrel vignetting
        vig = np.clip(1.0 - 0.28 * r2, 0.45, 1.0)[:, :, None]
        lin = lin_ca * vig

    elif mode == "film_sensor":
        # 1) Kodak Vision3 Red-Orange Film Halation (bright highlights scatter through emulsion base into red layer!)
        hi = np.maximum(lin - 0.52, 0.0)
        hal_r = gaussian_blur_2d(hi[:, :, 0] + 0.6 * hi[:, :, 1], 14.0, 14.0)
        hal_g = gaussian_blur_2d(hi[:, :, 0] * 0.35, 9.0, 9.0)
        lin[:, :, 0] += hal_r * 0.55
        lin[:, :, 1] += hal_g * 0.22

        # Subtle warm optical lens bloom
        bloom = gaussian_blur_2d(np.maximum(lin - 0.45, 0.0), 8.0, 8.0)
        lin += bloom * 0.22

        # 2) True Heteroscedastic Poisson Photon Shot Noise (sigma = sqrt(N), SNR = sqrt(N)!)
        rng = np.random.default_rng(77)
        photon_gain = 180.0  # Low-light ISO 3200 cinema sensor full-well scaling
        photons = np.maximum(lin * photon_gain, 0.0)
        noisy_photons = rng.poisson(photons).astype(np.float32)
        # Plus minimal electronic read noise
        read_noise = rng.normal(0.0, 0.0045, size=lin.shape).astype(np.float32)
        lin = np.clip(noisy_photons / photon_gain + read_noise, 0.0, 1.0)

        # Gentle natural lens vignetting
        vig = np.clip(1.0 - 0.18 * r2, 0.55, 1.0)[:, :, None]
        lin *= vig

    out_srgb = np.clip(np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(out_srgb).save(out_path, optimize=True)


def main():
    t0 = time.time()
    scene, cam_d = build_optical_bench_scene()

    configs = [
        # (key, use_dof, fstop, blades, ratio, view_tx, look, exp, post, fname, label)
        ("pinhole",    False, 16.0, 0, 1.0, "Standard", "None",          0.0, None,            "s18_v1_pinhole.png",    "A. Pinhole CG Camera (f/inf Sharp + Naive sRGB Clip — Sterile CG)"),
        ("spherical",  True,   1.2, 7, 1.0, "AgX",      "AgX - Punchy",  0.1, None,            "s18_v1_spherical.png",  "B. 85mm f/1.2 Spherical Prime (7-Blade Heptagonal CoC Bokeh + AgX)"),
        ("anamorphic", True,   1.2, 0, 2.0, "AgX",      "AgX - Punchy",  0.1, "anamorphic_ca", "s18_v1_anamorphic.png", "C. Anamorphic 2.0x Cinema Lens (Oval Bokeh + Lateral CA + Cyan Flare)"),
        ("sensor",     True,   1.2, 9, 1.0, "AgX",      "AgX - Punchy",  0.1, "film_sensor",   "s18_v1_sensor.png",     "D. Full Film/CMOS Sensor (Kodak Red Halation + Poisson Shot Noise)"),
    ]

    imgs = []
    for key, use_dof, fstop, blades, ratio, vtx, look, exp, post, fname, lbl in configs:
        ts = time.time()
        cam_d.dof.use_dof = use_dof
        cam_d.dof.aperture_fstop = fstop
        cam_d.dof.aperture_blades = blades
        cam_d.dof.aperture_ratio = ratio
        scene.view_settings.view_transform = vtx
        try:
            scene.view_settings.look = look
        except Exception:
            scene.view_settings.look = "None"
        scene.view_settings.exposure = exp

        raw_p = OUT_DIR / (f"_raw_{fname}" if post else fname)
        out_p = OUT_DIR / fname
        scene.render.filepath = str(raw_p)
        bpy.ops.render.render(write_still=True)
        if post:
            apply_optical_post(raw_p, out_p, post)
            raw_p.unlink(missing_ok=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (9, 10, 14))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #18 (Camera & Sensor Optics) — CoC Bokeh, Anamorphic CA, Halation & Poisson Noise", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(18, 20, 28))
        draw.text((x + 12, y + 12), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(58, 62, 78), width=2)

    plate = OUT_DIR / "study18_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #18 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
