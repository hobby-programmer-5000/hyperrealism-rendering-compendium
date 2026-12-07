#!/usr/bin/env python3
"""
Hyperrealism Study #19 (mm-cm Surface Entropy, Micro-Bevel & Imperfection Physics) — RunPod RTX 4090 Blender 4.2 Cycles OPTIX
Master Study Guide Pillar 4: "Too Clean = Fake!"
  - Precision machined vintage mechanical rangefinder lens & stepped shutter-dial housing resting on dark studio slate:
    stepped anodized-black aluminum barrels, machined knurled focus ring, engraved brass aperture collar, multi-coated optical glass front element!
  - 4 Scientific A/B Regimes (320 spp OptiX + OIDN + AgX):
    A. Sterile CAD Baseline (0mm Razor-Sharp 90-deg Edges + Uniform Scalar Roughness = 0.25 — Unmistakably Fake CG!)
    B. Physical Micro-Bevel Geometry (1.8mm Chamfer Modifier ONLY — Grazing Rim Highlights Spring to Life on Every Edge!)
    C. Spatial Entropy & Imperfection Maps (Oily Fingerprints + Fine Handling Scratches + Upward dot(N,up) Dust + Crevice AO!)
    D. Full Museum Patina & Leica Brassing (High-Curvature Pointiness Edge-Wear Breaking Through Black Lacquer to Exposed Brushed Brass!)
"""
import math
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study19")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_rangefinder_lens_assembly():
    """Build a multi-part precision machined mechanical rangefinder camera lens & shutter housing."""
    parts = []

    # 1) Main machined rectangular rangefinder body block (classic Leica-inspired beveled chassis)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.25, 0.44))
    body = bpy.context.active_object
    body.name = "CameraBody"
    body.scale = (1.68, 0.62, 0.88)
    bpy.ops.object.transform_apply(scale=True)
    parts.append(body)

    # Top deck stepped plate
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.25, 0.96))
    top_plate = bpy.context.active_object
    top_plate.name = "TopDeckPlate"
    top_plate.scale = (1.66, 0.60, 0.18)
    bpy.ops.object.transform_apply(scale=True)
    parts.append(top_plate)

    # Machined Shutter Speed Dial & Wind Lever Boss on top deck
    for name, loc, r, h in [
        ("ShutterDial",  ( 0.42, 0.25, 1.12), 0.14, 0.14),
        ("IsoDial",      (-0.56, 0.25, 1.11), 0.13, 0.12),
        ("ShutterBtn",   ( 0.68, 0.25, 1.10), 0.055, 0.10),
        ("HotShoeBase",  ( 0.00, 0.25, 1.07), 0.12, 0.045),
    ]:
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=r, depth=h, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        parts.append(obj)

    # 2) Stepped Machined Lens Barrel protruding forward along -Y (with crisp mechanical steps!)
    lens_steps = [
        ("MountFlange",   -0.12, 0.38, 0.14, 64),
        ("ApertureRing",  -0.27, 0.34, 0.16, 64),
        ("FocusBarrel",   -0.46, 0.36, 0.22, 64),
        ("FrontFilterRim",-0.63, 0.33, 0.13, 64),
    ]
    for name, yc, rad, dep, segs in lens_steps:
        bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=rad, depth=dep, location=(0.0, yc, 0.48), rotation=(math.pi * 0.5, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = name
        parts.append(obj)

    # 3) Machined Knurled Grip Ridges around FocusBarrel (36 crisp axial flutes!)
    bm_k = bmesh.new()
    for i in range(36):
        ang = i * 2.0 * math.pi / 36.0
        kx = 0.362 * math.cos(ang)
        kz = 0.48 + 0.362 * math.sin(ang)
        ret = bmesh.ops.create_cube(bm_k, size=1.0)
        for v in ret["verts"]:
            vx, vy, vz = v.co.x * 0.016, v.co.y * 0.17, v.co.z * 0.016
            # Rotate around Y axis to face radially outward
            rx = vx * math.cos(ang) - vz * math.sin(ang)
            rz = vx * math.sin(ang) + vz * math.cos(ang)
            v.co = Vector((kx + rx, -0.46 + vy, kz + rz))
    bmesh.ops.recalc_face_normals(bm_k, faces=bm_k.faces)
    mk = bpy.data.meshes.new("KnurlFlutes")
    bm_k.to_mesh(mk); bm_k.free()
    knurl = bpy.data.objects.new("KnurlFlutes", mk)
    bpy.context.collection.objects.link(knurl)
    parts.append(knurl)

    # 4) Multi-coated Convex Front Optical Glass Lens Element (gleaming emerald-magenta AR coating recessed inside front bezel!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.285, depth=0.05, location=(0.0, -0.675, 0.48), rotation=(math.pi * 0.5, 0.0, 0.0))
    baffle = bpy.context.active_object
    baffle.name = "LensInnerBaffle"
    m_baf = bpy.data.materials.new("MatteBaffle")
    m_baf.use_nodes = True
    m_baf.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.008, 0.008, 0.010, 1.0)
    m_baf.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
    baffle.data.materials.append(m_baf)

    # Outer front brass/black lens retaining ring lip
    bpy.ops.mesh.primitive_torus_add(major_radius=0.30, minor_radius=0.028, location=(0.0, -0.695, 0.48), rotation=(math.pi * 0.5, 0.0, 0.0))
    ret_ring = bpy.context.active_object
    ret_ring.name = "FrontRetainingRing"
    bpy.ops.object.shade_smooth()
    parts.append(ret_ring)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.28, location=(0.0, -0.64, 0.48))
    glass = bpy.context.active_object
    glass.name = "FrontOpticalElement"
    glass.scale = (1.0, 0.32, 1.0)
    bpy.ops.object.shade_smooth()
    m_lens = bpy.data.materials.new("MultiCoatedOpticalGlass")
    m_lens.use_nodes = True
    ntl = m_lens.node_tree
    bsdf_l = ntl.nodes["Principled BSDF"]
    bsdf_l.inputs["Base Color"].default_value = (0.02, 0.09, 0.08, 1.0)
    bsdf_l.inputs["Roughness"].default_value = 0.01
    bsdf_l.inputs["IOR"].default_value = 1.62
    bsdf_l.inputs["Transmission Weight"].default_value = 0.92
    bsdf_l.inputs["Coat Weight"].default_value = 1.0
    bsdf_l.inputs["Coat Tint"].default_value = (0.32, 0.95, 0.72, 1.0)  # Iconic Leica emerald-cyan AR coating!
    bsdf_l.inputs["Coat Roughness"].default_value = 0.01
    glass.data.materials.append(m_lens)

    # 5) Viewfinder Glass Window on upper left of body
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.54, -0.065, 0.72))
    vf = bpy.context.active_object
    vf.scale = (0.24, 0.02, 0.16)
    vf.data.materials.append(m_lens)

    # Add Bevel modifiers to all mechanical parts (disabled in Regime A, enabled in B/C/D!) + smooth cylindrical shading!
    bevel_mods = []
    for obj in parts:
        if obj.name != "FrontRetainingRing":
            mod = obj.modifiers.new("MicroBevel", "BEVEL")
            mod.width = 0.018 if obj.name in ("CameraBody", "TopDeckPlate") else 0.009
            mod.segments = 4
            mod.limit_method = "ANGLE"
            mod.angle_limit = math.radians(32.0)
            bevel_mods.append(mod)
        # Smooth shading + EdgeSplit at 38 deg gives silky CNC cylindrical barrels with crisp flat steps!
        for p in obj.data.polygons:
            p.use_smooth = True
        es = obj.modifiers.new("SharpSplit", "EDGE_SPLIT")
        es.split_angle = math.radians(38.0)

    return parts, bevel_mods


def make_metal_material(mode: str):
    """Build anodized black camera metal shader across 4 physical entropy/patina regimes."""
    mat = bpy.data.materials.new(f"CameraMetal_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if mode in ("sterile_cg", "micro_bevel"):
        # Uniform sterile anodized black paint — zero fingerprints, zero scratches, zero dust, zero edge wear!
        bsdf.inputs["Base Color"].default_value = (0.042, 0.043, 0.046, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.25
        bsdf.inputs["Roughness"].default_value = 0.26
        bsdf.inputs["Coat Weight"].default_value = 0.35
        bsdf.inputs["Coat Roughness"].default_value = 0.18
        return mat

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # 1) Oily Fingerprint Smudges (wavy Voronoi/Noise patches changing surface roughness 0.12 <-> 0.44!)
    n_smudge = nt.nodes.new("ShaderNodeTexNoise")
    n_smudge.inputs["Scale"].default_value = 4.2
    n_smudge.inputs["Detail"].default_value = 6.0
    n_smudge.inputs["Distortion"].default_value = 1.4
    nt.links.new(tc.outputs["Object"], n_smudge.inputs["Vector"])

    # 2) Fine Micro-Scratches (high-frequency anisotropic stretched noise!)
    map_s = nt.nodes.new("ShaderNodeMapping")
    map_s.inputs["Scale"].default_value = (28.0, 4.0, 28.0)
    nt.links.new(tc.outputs["Object"], map_s.inputs["Vector"])
    n_scr = nt.nodes.new("ShaderNodeTexNoise")
    n_scr.inputs["Scale"].default_value = 5.5
    n_scr.inputs["Detail"].default_value = 12.0
    n_scr.inputs["Roughness"].default_value = 0.75
    nt.links.new(map_s.outputs["Vector"], n_scr.inputs["Vector"])

    # Combine smudge + micro-scratches for spatial roughness variation
    r_mix = nt.nodes.new("ShaderNodeMath"); r_mix.operation = "MULTIPLY_ADD"
    r_mix.inputs[1].default_value = 0.34
    r_mix.inputs[2].default_value = 0.12
    nt.links.new(n_smudge.outputs["Fac"], r_mix.inputs[0])

    # 3) Upward-Facing Dust Settling: dot(Normal, (0, 0, 1))^3 modulated by fine dusty grain!
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    up_cl = nt.nodes.new("ShaderNodeMapRange")
    up_cl.inputs["From Min"].default_value = 0.52
    up_cl.inputs["From Max"].default_value = 0.96
    up_cl.clamp = True
    nt.links.new(sep_n.outputs["Z"], up_cl.inputs["Value"])

    n_dust = nt.nodes.new("ShaderNodeTexNoise")
    n_dust.inputs["Scale"].default_value = 26.0
    n_dust.inputs["Detail"].default_value = 10.0
    nt.links.new(tc.outputs["Object"], n_dust.inputs["Vector"])

    dust_mask = nt.nodes.new("ShaderNodeMath"); dust_mask.operation = "MULTIPLY"
    nt.links.new(up_cl.outputs["Result"], dust_mask.inputs[0])
    dust_hi = nt.nodes.new("ShaderNodeMapRange")
    dust_hi.inputs["From Min"].default_value = 0.42
    dust_hi.inputs["From Max"].default_value = 0.78
    dust_hi.inputs["To Max"].default_value = 0.55
    dust_hi.clamp = True
    nt.links.new(n_dust.outputs["Fac"], dust_hi.inputs["Value"])
    nt.links.new(dust_hi.outputs["Result"], dust_mask.inputs[1])

    # 4) Crevice Ambient Occlusion (trapped dark grime inside mechanical seams!)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.16

    # Base anodized black mixed with warm pale micro-dust on upward faces
    mix_dust_col = nt.nodes.new("ShaderNodeMix"); mix_dust_col.data_type = "RGBA"
    mix_dust_col.inputs[6].default_value = (0.036, 0.037, 0.040, 1.0)  # Deep black anodized lacquer
    mix_dust_col.inputs[7].default_value = (0.28, 0.27, 0.25, 1.0)     # Settled fine studio dust
    nt.links.new(dust_mask.outputs["Value"], mix_dust_col.inputs[0])

    # Darken crevices with AO
    mix_ao = nt.nodes.new("ShaderNodeMix"); mix_ao.data_type = "RGBA"; mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs[0].default_value = 0.85
    nt.links.new(mix_dust_col.outputs[2], mix_ao.inputs[6])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs[7])

    # Dust makes upward surfaces matte (raises roughness to 0.78)
    mix_r_dust = nt.nodes.new("ShaderNodeMix"); mix_r_dust.data_type = "FLOAT"
    mix_r_dust.inputs[3].default_value = 0.78
    nt.links.new(dust_mask.outputs["Value"], mix_r_dust.inputs[0])
    nt.links.new(r_mix.outputs["Value"], mix_r_dust.inputs[2])

    # Subtle micro-scratch + lacquer orange-peel bump
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(n_scr.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if mode == "entropy_maps":
        nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
        bsdf.inputs["Metallic"].default_value = 0.28
        nt.links.new(mix_r_dust.outputs[0], bsdf.inputs["Roughness"])
        bsdf.inputs["Coat Weight"].default_value = 0.35
        nt.links.new(r_mix.outputs["Value"], bsdf.inputs["Coat Roughness"])
        return mat

    # Mode D: FULL MUSEUM PATINA & LEICA "BRASSING" EDGE WEAR!
    # High-curvature exposed edges (Geometry Pointiness + inverse Bevel-normal contrast + noisy chipping) break through black paint to warm gleaming brass!
    bev_n = nt.nodes.new("ShaderNodeBevel")
    bev_n.samples = 8
    bev_n.inputs["Radius"].default_value = 0.028

    # Edge detector = 1.0 - dot(TrueNormal, BevelNormal) -> lights up EVERY convex mechanical chamfer & flute!
    dot_e = nt.nodes.new("ShaderNodeVectorMath"); dot_e.operation = "DOT_PRODUCT"
    nt.links.new(geom.outputs["Normal"], dot_e.inputs[0])
    nt.links.new(bev_n.outputs["Normal"], dot_e.inputs[1])

    inv_e = nt.nodes.new("ShaderNodeMapRange")
    inv_e.inputs["From Min"].default_value = 0.996
    inv_e.inputs["From Max"].default_value = 0.920
    inv_e.inputs["To Min"].default_value = 0.0
    inv_e.inputs["To Max"].default_value = 1.0
    inv_e.clamp = True
    nt.links.new(dot_e.outputs["Value"], inv_e.inputs["Value"])

    # Break up uniform edge wear with organic finger-rub noise so it looks genuinely handled over 40 years!
    n_wear = nt.nodes.new("ShaderNodeTexNoise")
    n_wear.inputs["Scale"].default_value = 8.5
    n_wear.inputs["Detail"].default_value = 10.0
    n_wear.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n_wear.inputs["Vector"])

    wear_mul = nt.nodes.new("ShaderNodeMath"); wear_mul.operation = "MULTIPLY"
    nt.links.new(inv_e.outputs["Result"], wear_mul.inputs[0])
    nt.links.new(n_wear.outputs["Fac"], wear_mul.inputs[1])

    brass_mask = nt.nodes.new("ShaderNodeMapRange")
    brass_mask.inputs["From Min"].default_value = 0.14
    brass_mask.inputs["From Max"].default_value = 0.42
    brass_mask.clamp = True
    nt.links.new(wear_mul.outputs["Value"], brass_mask.inputs["Value"])

    # Blend Black Anodized Paint (with dust/AO) -> Exposed Warm Gleaming Brushed Brass!
    mix_brass_col = nt.nodes.new("ShaderNodeMix"); mix_brass_col.data_type = "RGBA"
    mix_brass_col.inputs[7].default_value = (0.86, 0.64, 0.24, 1.0)  # Authentic aged Leica brass!
    nt.links.new(brass_mask.outputs["Result"], mix_brass_col.inputs[0])
    nt.links.new(mix_ao.outputs[2], mix_brass_col.inputs[6])
    nt.links.new(mix_brass_col.outputs[2], bsdf.inputs["Base Color"])

    mix_met = nt.nodes.new("ShaderNodeMix"); mix_met.data_type = "FLOAT"
    mix_met.inputs[2].default_value = 0.24  # Black enamel paint
    mix_met.inputs[3].default_value = 1.00  # Pure bare brass metal!
    nt.links.new(brass_mask.outputs["Result"], mix_met.inputs[0])
    nt.links.new(mix_met.outputs[0], bsdf.inputs["Metallic"])

    mix_r_final = nt.nodes.new("ShaderNodeMix"); mix_r_final.data_type = "FLOAT"
    mix_r_final.inputs[3].default_value = 0.18  # Burnished shiny worn brass edges!
    nt.links.new(brass_mask.outputs["Result"], mix_r_final.inputs[0])
    nt.links.new(mix_r_dust.outputs[0], mix_r_final.inputs[2])
    nt.links.new(mix_r_final.outputs[0], bsdf.inputs["Roughness"])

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
    scene.cycles.samples = 320
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.008
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 12

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.25

    world = bpy.data.worlds.new("ProductStudio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.015, 0.017, 0.022, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.5

    # Matte textured dark slate product-photography workbench
    bpy.ops.mesh.primitive_plane_add(size=16.0, location=(0, 0, 0))
    floor = bpy.context.active_object
    mf = bpy.data.materials.new("DarkSlateDesk")
    mf.use_nodes = True
    ntf = mf.node_tree
    bsdf_f = ntf.nodes["Principled BSDF"]
    bsdf_f.inputs["Base Color"].default_value = (0.032, 0.034, 0.038, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.42
    nf = ntf.nodes.new("ShaderNodeTexNoise"); nf.inputs["Scale"].default_value = 24.0; nf.inputs["Detail"].default_value = 10.0
    bf = ntf.nodes.new("ShaderNodeBump"); bf.inputs["Strength"].default_value = 0.14
    ntf.links.new(nf.outputs["Fac"], bf.inputs["Height"])
    ntf.links.new(bf.outputs["Normal"], bsdf_f.inputs["Normal"])
    floor.data.materials.append(mf)

    parts, bevel_mods = build_rangefinder_lens_assembly()

    # Crisp product-photography strip softboxes (designed to rake across micro-bevels, fingerprints & brass edges!)
    def add_strip(name, loc, tgt, energy, sx, sy, col):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy; ld.shape = "RECTANGLE"; ld.size = sx; ld.size_y = sy; ld.color = col
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()

    add_strip("TopRakingStrip", (-1.1, -0.8, 2.4), (0.0, 0.0, 0.55), 145.0, 2.4, 0.65, (1.0, 0.96, 0.90))
    add_strip("CoolRimStrip",   ( 2.2,  1.2, 1.8), (0.0, 0.0, 0.55), 165.0, 0.8, 2.2,  (0.76, 0.88, 1.0))
    add_strip("WarmFrontFill",  (-2.0, -2.2, 1.0), (0.0, 0.0, 0.50),  58.0, 1.6, 1.2, (1.0, 0.88, 0.76))

    cam_d = bpy.data.cameras.new("MacroCam")
    cam_d.lens = 64.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = 5.6
    cam_o = bpy.data.objects.new("MacroCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((-1.95, -2.45, 1.55))
    tgt = Vector((-0.02, -0.05, 0.56))
    d = tgt - cam_o.location
    cam_o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = d.length
    scene.camera = cam_o

    return scene, parts, bevel_mods


def main():
    t0 = time.time()
    scene, parts, bevel_mods = setup_scene()

    configs = [
        ("sterile_cg",   False, "s19_v1_sterile.png",  "A. Sterile CAD Baseline (0mm Sharp 90-deg Edges + Uniform Roughness)"),
        ("micro_bevel",  True,  "s19_v1_bevel.png",    "B. Micro-Bevel Geometry (1.6mm Chamfers Catching Grazing Rim Highlights)"),
        ("entropy_maps", True,  "s19_v1_entropy.png",  "C. Surface Entropy (Fingerprints, Scratches, dot(N,up) Dust & Crevice AO)"),
        ("brass_patina", True,  "s19_v1_patina.png",   "D. Full Patina & Leica Brassing (High-Curvature Worn Edges -> Bare Brass)"),
    ]

    imgs = []
    for mode, use_bevel, fname, lbl in configs:
        ts = time.time()
        for m in bevel_mods:
            m.show_render = use_bevel
        mat = make_metal_material(mode)
        for obj in parts:
            obj.data.materials.clear()
            obj.data.materials.append(mat)
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (10, 11, 13))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #19 (Surface Entropy) — Micro-Bevel, Dust, Fingerprints & Leica Brassing (OptiX)", fill=(240, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(20, 22, 26))
        draw.text((x + 12, y + 12), lbl, fill=(234, 230, 224), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(62, 66, 76), width=2)

    plate = OUT_DIR / "study19_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #19 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
