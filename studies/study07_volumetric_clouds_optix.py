#!/usr/bin/env python3
"""
Hyperrealism Study #07 (km Planetary Atmospheric Multi-Scattering) — RunPod RTX 4090 Blender 4.2 Cycles OPTIX
True 64-Bounce Heterogeneous 3D Volumetric Multi-Scattering Cumulonimbus Clouds + Alpine Peak + Nishita Sky!
  - A. Single-Scattering Baseline (volume_bounces = 0 -> dark soot-grey clouds!)
  - B. 4-Bounce Partial Scattering (volume_bounces = 4 -> still dark core)
  - C. Full 64-Bounce Multi-Scattering Cumulonimbus + Nishita Golden-Hour Alpenglow (Henyey-Greenstein g=0.72)
  - D. Backlit Sunset Silver Lining & Volumetric Crepuscular God-Rays (Sun 3 deg behind cloud)
"""
import math
import time
from pathlib import Path

import bpy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study07")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_alpine_terrain():
    """High-resolution 320x320 ridged-multifractal Dolomite alpine massif with snow slopes & sheer spires."""
    N = 280
    xs = np.linspace(-38.0, 38.0, N, dtype=np.float32)
    ys = np.linspace(-38.0, 38.0, N, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Multi-octave deterministic ridged multifractal terrain
    def hash2(ix, iy):
        n = np.sin(ix * 127.1 + iy * 311.7) * 43758.5453
        return n - np.floor(n)

    def vnoise(x, y):
        ix, iy = np.floor(x), np.floor(y)
        fx, fy = x - ix, y - iy
        ux, uy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)
        a = hash2(ix, iy)
        b = hash2(ix + 1.0, iy)
        c = hash2(ix, iy + 1.0)
        d = hash2(ix + 1.0, iy + 1.0)
        return (a * (1.0 - ux) + b * ux) * (1.0 - uy) + (c * (1.0 - ux) + d * ux) * uy

    Z = np.zeros_like(X)
    amp = 6.2
    freq = 0.055
    weight = np.ones_like(X)
    px, py = X.copy(), Y.copy()
    for _ in range(6):
        n = 1.0 - np.abs(vnoise(px * freq + 17.3, py * freq - 9.1) * 2.0 - 1.0)
        n = n * n * weight
        weight = np.clip(n * 1.8, 0.15, 1.0)
        Z += n * amp
        # Rotate domain
        nx = 0.8 * px - 0.6 * py
        ny = 0.6 * px + 0.8 * py
        px, py = nx, ny
        freq *= 2.08
        amp *= 0.48

    # Sculpt dramatic hero Dolomite ridge across midground (y ~ 8..22) and deep foreground valley!
    ridge_mask = np.exp(-((Y - 12.0) / 14.0) ** 2) * (1.25 - 0.35 * np.exp(-((X + 2.0) / 10.0) ** 2))
    hero_peak = 8.5 * np.exp(-(((X + 6.5) / 7.5) ** 2 + ((Y - 13.5) / 6.5) ** 2))
    right_peak = 7.2 * np.exp(-(((X - 10.5) / 8.0) ** 2 + ((Y - 15.0) / 7.0) ** 2))
    valley = -2.2 * np.exp(-((Y + 8.0) / 10.0) ** 2)
    Z = Z * (0.45 + 0.85 * ridge_mask) + hero_peak + right_peak + valley

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).tolist()
    faces = []
    for j in range(N - 1):
        row0 = j * N
        row1 = (j + 1) * N
        for i in range(N - 1):
            faces.append((row0 + i, row0 + i + 1, row1 + i + 1, row1 + i))

    mesh = bpy.data.meshes.new("DolomiteMassifMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("DolomiteMassif", mesh)
    bpy.context.collection.objects.link(obj)
    for p in mesh.polygons:
        p.use_smooth = True

    # Procedural Alpine Limestone + High-Altitude Snow & Valley Pine Shader
    mat = bpy.data.materials.new("AlpineRockSnow")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.35
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.65

    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nt.links.new(geom.outputs["Position"], sep_p.inputs["Vector"])
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    # Snow mask: high altitude AND flatter ledges (Normal.Z > 0.65)
    math_alt = nt.nodes.new("ShaderNodeMapRange")
    math_alt.inputs["From Min"].default_value = 5.5
    math_alt.inputs["From Max"].default_value = 10.5
    nt.links.new(sep_p.outputs["Z"], math_alt.inputs["Value"])

    math_slope = nt.nodes.new("ShaderNodeMapRange")
    math_slope.inputs["From Min"].default_value = 0.52
    math_slope.inputs["From Max"].default_value = 0.78
    nt.links.new(sep_n.outputs["Z"], math_slope.inputs["Value"])

    snow_mul = nt.nodes.new("ShaderNodeMath")
    snow_mul.operation = "MULTIPLY"
    nt.links.new(math_alt.outputs["Result"], snow_mul.inputs[0])
    nt.links.new(math_slope.outputs["Result"], snow_mul.inputs[1])

    # Limestone dolomite rock color variation
    mix_rock = nt.nodes.new("ShaderNodeMix")
    mix_rock.data_type = "RGBA"
    mix_rock.inputs["A"].default_value = (0.14, 0.135, 0.13, 1.0)
    mix_rock.inputs["B"].default_value = (0.34, 0.31, 0.28, 1.0)
    nt.links.new(noise.outputs["Fac"], mix_rock.inputs["Factor"])

    mix_snow = nt.nodes.new("ShaderNodeMix")
    mix_snow.data_type = "RGBA"
    mix_snow.inputs["B"].default_value = (0.86, 0.89, 0.94, 1.0)
    nt.links.new(snow_mul.outputs["Value"], mix_snow.inputs["Factor"])
    nt.links.new(mix_rock.outputs["Result"], mix_snow.inputs["A"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.4
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])

    bsdf.inputs["Roughness"].default_value = 0.82
    nt.links.new(mix_snow.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def build_cumulonimbus_volume():
    """Hero towering multi-lobe 3D heterogeneous volumetric cumulonimbus cloud + valley mist."""
    # Hero Cumulonimbus Volume Domain (sculpted by 3D spherical SDF lobes + multi-scale Worley/Perlin billows!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.5, 16.0, 14.5))
    cloud = bpy.context.active_object
    cloud.name = "HeroCumulonimbus"
    cloud.scale = (26.0, 16.0, 14.0)

    mat = bpy.data.materials.new("CumulonimbusVol")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (0.985, 0.985, 0.99, 1.0)  # Pure water droplet albedo ~0.99!
    pv.inputs["Anisotropy"].default_value = 0.72  # Mie forward scattering (silver lining!)
    nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Object coords are in [-0.5, +0.5]^3! Build 3 billowing cumulus turrets!
    def sphere_lobe(center, scale_vec):
        sub = nt.nodes.new("ShaderNodeVectorMath")
        sub.operation = "SUBTRACT"
        sub.inputs[1].default_value = center
        nt.links.new(tc.outputs["Object"], sub.inputs[0])
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = scale_vec
        nt.links.new(sub.outputs["Vector"], mul.inputs[0])
        ln = nt.nodes.new("ShaderNodeVectorMath")
        ln.operation = "LENGTH"
        nt.links.new(mul.outputs["Vector"], ln.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.15
        mr.inputs["From Max"].default_value = 0.48
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        mr.clamp = True
        nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
        return mr.outputs["Result"]

    lobe_main = sphere_lobe((0.0, 0.0, -0.05), (1.05, 1.15, 0.95))
    lobe_tower = sphere_lobe((0.08, -0.02, 0.18), (1.35, 1.35, 1.15))
    lobe_left = sphere_lobe((-0.24, 0.05, -0.14), (1.25, 1.30, 1.45))
    lobe_right = sphere_lobe((0.26, 0.02, -0.16), (1.25, 1.30, 1.50))

    m1 = nt.nodes.new("ShaderNodeMath"); m1.operation = "MAXIMUM"
    nt.links.new(lobe_main, m1.inputs[0]); nt.links.new(lobe_tower, m1.inputs[1])
    m2 = nt.nodes.new("ShaderNodeMath"); m2.operation = "MAXIMUM"
    nt.links.new(lobe_left, m2.inputs[0]); nt.links.new(lobe_right, m2.inputs[1])
    m_all = nt.nodes.new("ShaderNodeMath"); m_all.operation = "MAXIMUM"
    nt.links.new(m1.outputs["Value"], m_all.inputs[0]); nt.links.new(m2.outputs["Value"], m_all.inputs[1])

    # Crisp billowing cumulus cauliflower detail (Schneider 2015 Perlin-Worley multi-scale erosion!)
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 6.2
    n_macro.inputs["Detail"].default_value = 14.0
    n_macro.inputs["Roughness"].default_value = 0.64
    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 13.5
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    inv_vor = nt.nodes.new("ShaderNodeMath"); inv_vor.operation = "SUBTRACT"
    inv_vor.inputs[0].default_value = 1.0
    nt.links.new(vor.outputs["Distance"], inv_vor.inputs[1])

    blend_n = nt.nodes.new("ShaderNodeMix")
    blend_n.data_type = "FLOAT"
    blend_n.inputs["Factor"].default_value = 0.42
    nt.links.new(n_macro.outputs["Fac"], blend_n.inputs["A"])
    nt.links.new(inv_vor.outputs["Value"], blend_n.inputs["B"])

    erode = nt.nodes.new("ShaderNodeMath"); erode.operation = "SUBTRACT"
    nt.links.new(m_all.outputs["Value"], erode.inputs[0])
    mul_n = nt.nodes.new("ShaderNodeMath"); mul_n.operation = "MULTIPLY"
    mul_n.inputs[1].default_value = 0.68
    nt.links.new(blend_n.outputs["Result"], mul_n.inputs[0])
    nt.links.new(mul_n.outputs["Value"], erode.inputs[1])

    # Crisp cumulus silhouette ramp (narrow 0.14..0.24 transition -> sharp cauliflower puffs, not blurry fog!)
    dens_map = nt.nodes.new("ShaderNodeMapRange")
    dens_map.inputs["From Min"].default_value = 0.14
    dens_map.inputs["From Max"].default_value = 0.25
    dens_map.inputs["To Min"].default_value = 0.0
    dens_map.inputs["To Max"].default_value = 1.65
    dens_map.clamp = True
    nt.links.new(erode.outputs["Value"], dens_map.inputs["Value"])
    nt.links.new(dens_map.outputs["Result"], pv.inputs["Density"])

    cloud.data.materials.append(mat)

    # Low Alpine Valley Haze Layer (catches volumetric god-rays!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 4.0, 2.2))
    mist = bpy.context.active_object
    mist.name = "ValleyMist"
    mist.scale = (58.0, 46.0, 5.5)
    mat_m = bpy.data.materials.new("ValleyMistVol")
    mat_m.use_nodes = True
    ntm = mat_m.node_tree
    ntm.nodes.clear()
    om = ntm.nodes.new("ShaderNodeOutputMaterial")
    pvm = ntm.nodes.new("ShaderNodeVolumePrincipled")
    pvm.inputs["Color"].default_value = (0.85, 0.90, 0.98, 1.0)
    pvm.inputs["Anisotropy"].default_value = 0.65
    pvm.inputs["Density"].default_value = 0.012
    ntm.links.new(pvm.outputs["Volume"], om.inputs["Volume"])
    mist.data.materials.append(mat_m)
    return cloud, mist


def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 192
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.012
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 72
    scene.cycles.volume_bounces = 64
    scene.cycles.volume_step_rate = 0.5
    scene.cycles.volume_max_steps = 512

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -1.65

    # Exact Physical Nishita Sky (Rayleigh + Mie + Ozone Chappuis!)
    world = bpy.data.worlds.new("NishitaWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(0.545)
    sky.sun_intensity = 1.0
    sky.sun_elevation = math.radians(10.0)
    sky.sun_rotation = math.radians(-58.0)  # Golden raking side light across cloud & peaks!
    sky.altitude = 1800.0
    sky.air_density = 1.15
    sky.dust_density = 1.35
    sky.ozone_density = 1.80
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    build_alpine_terrain()
    build_cumulonimbus_volume()

    # 35mm Wide-Angle Landscape Camera looking across valley up at Dolomite peaks & towering Cumulonimbus!
    cam_d = bpy.data.cameras.new("LandscapeCam")
    cam_d.lens = 34.0
    cam_d.clip_end = 500.0
    cam_o = bpy.data.objects.new("LandscapeCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = (0.0, -20.0, 6.2)
    cam_o.rotation_euler = (math.radians(99.5), 0.0, 0.0)
    scene.camera = cam_o

    return scene, sky


def main():
    t0 = time.time()
    scene, sky = setup_scene()

    configs = [
        ("s7_v1_bounces0.png",  0,  10.0, -58.0, -1.65, "A. Single-Scattering Cloud (volume_bounces=0 — Dark Soot Game-Engine Look)"),
        ("s7_v1_bounces4.png",  4,  10.0, -58.0, -1.65, "B. Partial 4-Bounce Scattering (volume_bounces=4 — Muddy Shadow Core)"),
        ("s7_v1_bounces64.png", 64, 10.0, -58.0, -1.65, "C. Full 64-Bounce Multi-Scattering Cumulonimbus + Nishita Ozone Golden Hour"),
        ("s7_v1_backlit.png",   64,  9.5,   4.0, -1.85, "D. 64-Bounce Backlit Sunset Silver Lining (Sun Behind Cloud, HG g=0.72)"),
    ]

    imgs = []
    for fname, vb, elev_deg, rot_deg, exp, lbl in configs:
        ts = time.time()
        scene.cycles.volume_bounces = vb
        sky.sun_elevation = math.radians(elev_deg)
        sky.sun_rotation = math.radians(rot_deg)
        scene.view_settings.exposure = exp
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} (vb={vb}, {time.time()-ts:.2f}s)")

    # Build 2x2 A/B Proof Plate
    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (12, 13, 17))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #07 (km) — 64-Bounce Volumetric Multi-Scattering Clouds & Nishita Sky (Blender OptiX)", fill=(238, 240, 244), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(22, 25, 32))
        draw.text((x + 12, y + 12), lbl, fill=(224, 232, 242), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(58, 65, 78), width=2)

    plate = OUT_DIR / "study07_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #07 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
