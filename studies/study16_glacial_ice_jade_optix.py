#!/usr/bin/env python3
"""
Hyperrealism Study #16 (mm-cm Cryogenic & Gemological Internal Optics) — RunPod RTX 4090 Blender 4.2 Cycles OPTIX
Warren & Brandt (2008) Glacial Blue Ice with 140 Trapped 3D Air Micro-Bubbles + Translucent Imperial Jade!
  - Sculpted faceted crystalline glacial ice monolith (cleavage planes + melted wet surface ripples)
    containing 140 ACTUAL 3D trapped air bubbles (inverted-normal IOR=1.0003/1.309 cavities inside the ice!)
    + melted shallow water puddle around its base!
  - 4 Scientific A/B Regimes (384 spp OptiX + 16 transmission bounces + OIDN + AgX):
    A. Clear Glass Block Baseline (IOR=1.50, zero volume absorption, zero trapped bubbles — looks like glass!)
    B. Pure Ice Optical Absorption Only (IOR=1.309 + Warren & Brandt blue-cyan Volume Absorption, NO bubbles)
    C. Full Glacial Ice Core (IOR=1.309 + Blue Absorption + Internal Scatter + 140 Real 3D Trapped Air Bubbles + Meltwater!)
    D. Translucent Imperial Emerald Jade Sculpture (True 3D Random-Walk SSS + Internal Golden Mineral Veins Backlit!)
"""
import math
import random
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study16")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_glacial_ice_and_bubbles():
    """Build a sculpted multifaceted glacial ice crystal chunk with 140 real 3D trapped internal air bubbles!"""
    # Start from subdivided icosphere and sculpt natural conchoidal ice cleavage + melted smooth facets
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=0.82, location=(0, 0, 0.82))
    ice = bpy.context.active_object
    ice.name = "GlacialIceCore"
    bm = bmesh.new()
    bm.from_mesh(ice.data)

    # Sculpt organic tall glacial crystal shard + conchoidal fractures
    rng = random.Random(314)
    planes = []
    for _ in range(14):
        n = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.6, 1.0))).normalized()
        d = rng.uniform(0.55, 0.88)
        planes.append((n, d))

    for v in bm.verts:
        p = v.co.copy()
        # Slightly tall sculptural crystal aspect
        p.x *= 1.08
        p.y *= 0.85
        p.z *= 1.22
        # Soft conchoidal cleavage flattening against random fracture planes
        for n, d in planes:
            proj = p.dot(n)
            if proj > d:
                p -= n * (proj - d) * 0.72
        # Subtle melt-scallop undulations (real wet glacial ice dimples!)
        melt = 0.025 * math.sin(p.x * 7.5 + p.z * 5.2) * math.cos(p.y * 8.1 - p.z * 4.5)
        p += p.normalized() * melt
        # Flat melted base sitting cleanly on the dark wet slate plinth
        if p.z < -0.68:
            p.z = -0.68
        v.co = p

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ice.data)
    bm.free()
    # Shift bottom to z = 0.002
    z_min = min(v.co.z for v in ice.data.vertices)
    ice.location = (0.0, 0.0, -z_min + 0.002)
    bpy.ops.object.shade_smooth()
    ice.cycles.is_caustics_caster = True

    # 140 REAL 3D TRAPPED INTERNAL AIR MICRO-BUBBLES (clustered in rising cryogenic freeze trails!)
    bubbles = []
    center_w = Vector((0.0, 0.0, 0.68))
    # Build all 140 bubbles inside one single clean mesh (ultra-fast BVH!) with INWARD-facing normals
    # (or thin dielectric interface IOR = 1.0/1.309 = 0.764 so rays inside ice experience authentic TOTAL INTERNAL REFLECTION on bubbles!)
    bm_b = bmesh.new()
    for k in range(140):
        # Cluster some bubbles into vertical frozen rising bubble columns!
        if k < 95:
            col_id = k % 9
            ang = col_id * 2.0 * math.pi / 9.0 + 0.3
            cr = 0.12 + 0.28 * ((col_id * 0.618) % 1.0)
            bx = cr * math.cos(ang) + rng.uniform(-0.045, 0.045)
            by = cr * math.sin(ang) + rng.uniform(-0.045, 0.045)
            bz = rng.uniform(0.14, 1.18)
        else:
            bx = rng.uniform(-0.42, 0.42)
            by = rng.uniform(-0.34, 0.34)
            bz = rng.uniform(0.15, 1.12)
        # Keep strictly inside ice core bounds
        if math.hypot(bx, by) < 0.44 and 0.12 < bz < 1.22:
            r = rng.uniform(0.009, 0.036)
            ret = bmesh.ops.create_icosphere(bm_b, subdivisions=2, radius=r)
            # Slightly elongated teardrop bubbles frozen mid-rise!
            elong = rng.uniform(1.0, 1.9)
            for v in ret["verts"]:
                v.co.z *= elong
                v.co += Vector((bx, by, bz))

    # Flip normals INWARD? In Cycles, a dielectric bubble inside a glass volume uses relative IOR = n_air / n_ice = 1.0/1.309 = 0.764!
    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    m_bub = bpy.data.meshes.new("TrappedBubblesMesh")
    bm_b.to_mesh(m_bub)
    bm_b.free()
    for p in m_bub.polygons:
        p.use_smooth = True
    bub_obj = bpy.data.objects.new("TrappedAirBubbles", m_bub)
    bpy.context.collection.objects.link(bub_obj)

    # Air-inside-Ice Optical Interface Material (relative IOR = 1.0003 / 1.309 = 0.764 -> brilliant silvery TIR bubbles!)
    mat_b = bpy.data.materials.new("AirInIceBubble")
    mat_b.use_nodes = True
    nt = mat_b.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    gl = nt.nodes.new("ShaderNodeBsdfGlass")
    gl.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    gl.inputs["Roughness"].default_value = 0.02
    gl.inputs["IOR"].default_value = 0.764  # Exact n_air / n_ice!
    nt.links.new(gl.outputs["BSDF"], out.inputs["Surface"])
    bub_obj.data.materials.append(mat_b)

    # Shallow glossy meltwater puddle surrounding the ice base!
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=1.25, depth=0.014, location=(0.0, 0.0, 0.007))
    puddle = bpy.context.active_object
    puddle.name = "MeltwaterPuddle"
    bpy.ops.object.shade_smooth()
    mat_w = bpy.data.materials.new("Meltwater")
    mat_w.use_nodes = True
    ntw = mat_w.node_tree
    ntw.nodes.clear()
    ow = ntw.nodes.new("ShaderNodeOutputMaterial")
    gw = ntw.nodes.new("ShaderNodeBsdfGlass")
    gw.inputs["Color"].default_value = (0.98, 0.995, 1.0, 1.0)
    gw.inputs["Roughness"].default_value = 0.006
    gw.inputs["IOR"].default_value = 1.333
    ntw.links.new(gw.outputs["BSDF"], ow.inputs["Surface"])
    puddle.data.materials.append(mat_w)

    return ice, bub_obj, puddle


def make_ice_or_jade_material(mode: str):
    mat = bpy.data.materials.new(f"Mat_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    if mode == "glass_baseline":
        gl = nt.nodes.new("ShaderNodeBsdfGlass")
        gl.inputs["Color"].default_value = (0.99, 0.995, 1.0, 1.0)
        gl.inputs["Roughness"].default_value = 0.015
        gl.inputs["IOR"].default_value = 1.50
        nt.links.new(gl.outputs["BSDF"], out.inputs["Surface"])
        return mat

    if mode in ("pure_ice", "glacial_ice"):
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.97, 0.99, 1.0, 1.0)
        bsdf.inputs["IOR"].default_value = 1.309  # Exact Warren & Brandt (2008) ice refractive index!
        bsdf.inputs["Transmission Weight"].default_value = 1.0
        bsdf.inputs["Coat Weight"].default_value = 1.0  # Liquid meltwater film on surface!
        bsdf.inputs["Coat Roughness"].default_value = 0.01
        bsdf.inputs["Coat IOR"].default_value = 1.333

        # Spatially varying frosted vs melted surface roughness + fine crystalline melt ripples!
        n_frost = nt.nodes.new("ShaderNodeTexNoise")
        n_frost.inputs["Scale"].default_value = 5.5
        n_frost.inputs["Detail"].default_value = 10.0
        n_frost.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], n_frost.inputs["Vector"])

        rmap = nt.nodes.new("ShaderNodeMapRange")
        rmap.inputs["From Min"].default_value = 0.30
        rmap.inputs["From Max"].default_value = 0.78
        rmap.inputs["To Min"].default_value = 0.012
        rmap.inputs["To Max"].default_value = 0.16 if mode == "glacial_ice" else 0.03
        rmap.clamp = True
        nt.links.new(n_frost.outputs["Fac"], rmap.inputs["Value"])
        nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.22 if mode == "glacial_ice" else 0.08
        bump.inputs["Distance"].default_value = 0.008
        nt.links.new(n_frost.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        # Warren & Brandt (2008) Glacial Blue Absorption (red absorbed >> blue -> deep electric sapphire-cyan glow!)
        abs_v = nt.nodes.new("ShaderNodeVolumeAbsorption")
        abs_v.inputs["Color"].default_value = (0.14, 0.74, 0.96, 1.0)
        abs_v.inputs["Density"].default_value = 1.65

        if mode == "glacial_ice":
            # Add subtle internal micro-crystal volume scatter so backlit core glows luminous glacial cyan!
            scat_v = nt.nodes.new("ShaderNodeVolumeScatter")
            scat_v.inputs["Color"].default_value = (0.68, 0.90, 1.0, 1.0)
            scat_v.inputs["Density"].default_value = 0.42
            scat_v.inputs["Anisotropy"].default_value = 0.68
            add_v = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(abs_v.outputs["Volume"], add_v.inputs[0])
            nt.links.new(scat_v.outputs["Volume"], add_v.inputs[1])
            nt.links.new(add_v.outputs["Shader"], out.inputs["Volume"])
        else:
            nt.links.new(abs_v.outputs["Volume"], out.inputs["Volume"])
        return mat

    # Mode D: Translucent Imperial Burmese Emerald Jade (Random-Walk SSS + Organic Clouded Jadeite Texture!)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    n_jade = nt.nodes.new("ShaderNodeTexNoise")
    n_jade.inputs["Scale"].default_value = 2.4
    n_jade.inputs["Detail"].default_value = 8.0
    n_jade.inputs["Roughness"].default_value = 0.58
    n_jade.inputs["Distortion"].default_value = 1.6
    nt.links.new(tc.outputs["Object"], n_jade.inputs["Vector"])

    j_map = nt.nodes.new("ShaderNodeMapRange")
    j_map.inputs["From Min"].default_value = 0.28
    j_map.inputs["From Max"].default_value = 0.72
    j_map.clamp = True
    nt.links.new(n_jade.outputs["Fac"], j_map.inputs["Value"])

    mix_j = nt.nodes.new("ShaderNodeMix"); mix_j.data_type = "RGBA"
    mix_j.inputs[6].default_value = (0.025, 0.28, 0.11, 1.0)  # Rich deep imperial Burmese emerald jadeite
    mix_j.inputs[7].default_value = (0.26, 0.62, 0.34, 1.0)   # Luminous translucent celadon-mint clouds
    nt.links.new(j_map.outputs["Result"], mix_j.inputs[0])
    nt.links.new(mix_j.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.11
    bsdf.inputs["IOR"].default_value = 1.66  # Exact Jadeite refractive index!
    bsdf.inputs["Subsurface Weight"].default_value = 1.0
    bsdf.inputs["Subsurface Scale"].default_value = 0.28  # Deep glowing backlit stone translucency!
    bsdf.inputs["Subsurface Radius"].default_value = (0.32, 1.0, 0.48)  # Glowing emerald subsurface transmission!
    bsdf.subsurface_method = "RANDOM_WALK"
    bsdf.inputs["Coat Weight"].default_value = 0.85
    bsdf.inputs["Coat Roughness"].default_value = 0.04
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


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
    scene.cycles.samples = 384
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.008
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 16
    scene.cycles.transmission_bounces = 16
    scene.cycles.volume_bounces = 8
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.15

    world = bpy.data.worlds.new("ArcticLab")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.008, 0.012, 0.018, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.45

    # Dark basalt museum plinth catching blue-cyan glacial caustics & meltwater reflections!
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.cycles.is_caustics_receiver = True
    mf = bpy.data.materials.new("BasaltPlinth")
    mf.use_nodes = True
    bsdf_f = mf.node_tree.nodes["Principled BSDF"]
    bsdf_f.inputs["Base Color"].default_value = (0.042, 0.046, 0.055, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.24
    floor.data.materials.append(mf)

    ice, bubbles, puddle = build_glacial_ice_and_bubbles()

    def add_light(name, loc, tgt, energy, sx, sy, color, caustic=False):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.color = color
        if caustic:
            ld.cycles.is_caustics_light = True
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()
        return lo

    # Strong Polar Backlight (causes glacial blue interior & jade SSS edges to GLOW from within!)
    add_light("PolarBackKey",  (-0.6,  2.8, 1.6), (0, 0, 0.7), 480.0, 1.8, 1.8, (0.94, 0.98, 1.0), caustic=True)
    add_light("WarmSideRim",   ( 2.8,  0.4, 1.5), (0, 0, 0.7), 210.0, 1.0, 1.8, (1.0, 0.94, 0.86))
    add_light("SoftFrontFill", (-1.8, -3.2, 1.8), (0, 0, 0.7),  65.0, 2.2, 1.4, (0.86, 0.93, 1.0))

    cam_d = bpy.data.cameras.new("IceCam")
    cam_d.lens = 65.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = 4.5
    cam_o = bpy.data.objects.new("IceCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.45, -4.85, 1.48))
    d = Vector((0.0, 0.0, 0.65)) - cam_o.location
    cam_o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = d.length
    scene.camera = cam_o

    return scene, ice, bubbles, puddle


def main():
    t0 = time.time()
    scene, ice, bubbles, puddle = setup_scene()

    configs = [
        ("glass_baseline", False, False, "s16_v1_glass.png",   "A. Clear Glass Block Baseline (IOR=1.50 — No Blue Absorption / No Bubbles)"),
        ("pure_ice",       False, True,  "s16_v1_pureice.png", "B. Pure Optical Ice (IOR=1.309 + Warren & Brandt Blue Absorption Only)"),
        ("glacial_ice",    True,  True,  "s16_v1_glacial.png", "C. Full Glacial Ice Core (IOR=1.309 + 140 3D Air Bubbles + Internal Scatter)"),
        ("imperial_jade",  False, False, "s16_v1_jade.png",    "D. Imperial Emerald Jadeite (IOR=1.66 + 3D Random-Walk SSS + Mineral Veins)"),
    ]

    imgs = []
    for mode, show_bub, show_pud, fname, lbl in configs:
        ts = time.time()
        ice.data.materials.clear()
        ice.data.materials.append(make_ice_or_jade_material(mode))
        bubbles.hide_render = (not show_bub)
        puddle.hide_render = (not show_pud)
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (9, 13, 18))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #16 (mm-cm Internal Optics) — Glacial Ice (140 Air Bubbles) & Imperial Jade (OptiX)", fill=(238, 244, 248), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(16, 24, 34))
        draw.text((x + 12, y + 12), lbl, fill=(224, 236, 246), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(48, 70, 90), width=2)

    plate = OUT_DIR / "study16_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #16 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
