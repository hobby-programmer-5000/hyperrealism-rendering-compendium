#!/usr/bin/env python3
"""
Hyperrealism Study #13 (mm-cm Botanical Biophysics) — RunPod RTX 4090 Blender 4.2 Cycles OPTIX
PROSPECT Plant Leaf Optical Model: Backlit Chlorophyll Translucency, High-Res Reticulate Vascular Venation,
Satin Epicuticular Wax Sheen, Refractive Morning Dew Droplets & Autumn Anthocyanin Senescence!
"""
import math
import random
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study13")
TEX_DIR = Path("/workspace/studies/tex_s13")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TEX_DIR.mkdir(parents=True, exist_ok=True)


def generate_botanical_vein_textures():
    """Generate crisp 1024x1024 botanical vascular vein mask & organic autumn senescence pigment map."""
    H, W = 1024, 1024
    u = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    s = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]

    # 1) Central lignified midrib tapering cleanly from petiole (u=0) to drip-tip (u=1)
    mid_w = 0.028 * (1.0 - 0.78 * u) + 0.004
    midrib = np.exp(-((np.abs(s)) / mid_w) ** 2) * (1.0 - 0.25 * u)

    # 2) Curved pinnate primary lateral veins sweeping gracefully forward toward tip
    side_off = np.where(s >= 0.0, 0.032, 0.0)
    v_coord = (u - 0.25 * (np.abs(s) ** 1.32) + side_off) * 9.5
    d_lat = np.abs(v_coord - np.round(v_coord))
    lat_w = 0.055 * (1.0 - 0.50 * np.abs(s)) + 0.012
    lat_vein = np.exp(-(d_lat / lat_w) ** 2) * np.sin(np.pi * np.clip(u, 0.01, 0.99)) * (1.0 - 0.20 * np.abs(s))

    # 3) Delicate organic secondary/tertiary reticulate vein web (smooth multi-frequency harmonic web!)
    w1 = np.abs(np.sin((u * 26.0 + np.abs(s) * 18.0 + 0.45 * np.sin(u * 14.0)) * np.pi))
    w2 = np.abs(np.sin((u * 38.0 - np.abs(s) * 28.0 + 0.35 * np.cos(s * 12.0)) * np.pi))
    web = np.exp(-(w1 / 0.09) ** 2) * 0.42 + np.exp(-(w2 / 0.08) ** 2) * 0.30

    vein = np.clip(np.maximum.reduce([midrib, lat_vein * 0.88, web * 0.65]), 0.0, 1.0)

    # Smooth organic autumn senescence map (golden carotenoid center -> ruby anthocyanin edges + mottled spots!)
    mottle = (
        0.5
        + 0.22 * np.sin(u * 11.0 + 0.8 * np.cos(s * 9.0)) * np.cos(s * 8.5 - 0.5 * u * 7.0)
        + 0.14 * np.sin(u * 23.0 - s * 19.0)
        + 0.10 * np.cos(u * 37.0 + s * 31.0)
    )
    edge_dist = np.clip(np.abs(s) * 0.85 + u * 0.42 + (mottle - 0.5) * 0.45, 0.0, 1.0)

    vein_path = TEX_DIR / "leaf_veins.png"
    sen_path = TEX_DIR / "leaf_senescence.png"
    Image.fromarray((vein * 255.0).astype(np.uint8), mode="L").save(vein_path)
    Image.fromarray((edge_dist * 255.0).astype(np.uint8), mode="L").save(sen_path)
    return vein_path, sen_path


def build_botanical_leaf_and_dew():
    """Build smooth 3D curved botanical leaf mesh (+Z upward normals!) + curving petiole + 18 refractive dew drops."""
    nu, nv = 160, 100
    verts, faces, uvs = [], [], []

    def leaf_half_width(u):
        return 0.72 * math.sin(math.pi * (u ** 0.72)) * (1.0 - 0.16 * u)

    def eval_z(u, s):
        arch_z = 0.26 * math.sin(u * math.pi) - 0.12 * (u ** 2.2)
        trough_z = 0.09 * (abs(s) ** 1.35) * math.sin(u * math.pi)
        ripple_z = 0.015 * math.sin(u * 22.0 + abs(s) * 4.0) * (abs(s) ** 1.5)
        return arch_z + trough_z + ripple_z

    for iu in range(nu + 1):
        u = iu / nu
        hw = max(leaf_half_width(u), 0.004)
        for iv in range(nv + 1):
            s = (iv / nv) * 2.0 - 1.0
            x = (u - 0.5) * 2.55
            y = s * hw
            z = eval_z(u, s)
            verts.append((x, y, z))
            uvs.append((u, 0.5 * (s + 1.0)))

    for iu in range(nu):
        for iv in range(nv):
            a = iu * (nv + 1) + iv
            b = a + 1
            c = (iu + 1) * (nv + 1) + iv + 1
            d = (iu + 1) * (nv + 1) + iv
            faces.append((a, d, c, b))  # Exact +Z upward normal!

    mesh = bpy.data.meshes.new("BotanicalLeafMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            uv_layer.data[li].uv = uvs[mesh.loops[li].vertex_index]
        poly.use_smooth = True

    leaf = bpy.data.objects.new("BotanicalLeaf", mesh)
    bpy.context.collection.objects.link(leaf)

    # Curving petiole stem
    sc = bpy.data.curves.new("Petiole", type="CURVE")
    sc.dimensions = "3D"
    sc.bevel_depth = 0.022
    sc.bevel_resolution = 4
    sp = sc.splines.new("BEZIER")
    sp.bezier_points.add(2)
    for k, (pt, rad) in enumerate([((-1.26, 0.0, 0.0), 0.85), ((-1.58, -0.04, -0.06), 1.0), ((-1.92, -0.10, -0.24), 1.25)]):
        sp.bezier_points[k].co = pt
        sp.bezier_points[k].radius = rad
        sp.bezier_points[k].handle_left_type = "AUTO"
        sp.bezier_points[k].handle_right_type = "AUTO"
    stem = bpy.data.objects.new("Petiole", sc)
    bpy.context.collection.objects.link(stem)

    # 18 Perched 3D Refractive Morning Dew Droplets (IOR=1.333)
    rng = random.Random(2026)
    dew_objs = []
    for _ in range(18):
        u = rng.uniform(0.14, 0.86)
        s = rng.uniform(-0.72, 0.72)
        if abs(s) < 0.09:
            s = 0.16 if s >= 0 else -0.16
        hw = leaf_half_width(u)
        x = (u - 0.5) * 2.55
        y = s * hw
        z = eval_z(u, s)
        r = rng.uniform(0.024, 0.056)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=r, location=(x, y, z + r * 0.56))
        d = bpy.context.active_object
        d.scale = (1.0, 1.0, 0.66)
        bpy.ops.object.shade_smooth()
        dew_objs.append(d)

    m_dew = bpy.data.materials.new("MorningDew")
    m_dew.use_nodes = True
    nt = m_dew.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    gl = nt.nodes.new("ShaderNodeBsdfGlass")
    gl.inputs["Color"].default_value = (0.99, 1.0, 1.0, 1.0)
    gl.inputs["Roughness"].default_value = 0.005
    gl.inputs["IOR"].default_value = 1.333
    nt.links.new(gl.outputs["BSDF"], out.inputs["Surface"])
    for d in dew_objs:
        d.data.materials.append(m_dew)

    return leaf, stem, dew_objs


def make_leaf_material(mode: str, vein_img, sen_img):
    mat = bpy.data.materials.new(f"Leaf_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    if mode == "opaque":
        bsdf.inputs["Base Color"].default_value = (0.048, 0.165, 0.025, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.65
        bsdf.inputs["Specular IOR Level"].default_value = 0.15
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    if mode == "uniform_trans":
        bsdf.inputs["Base Color"].default_value = (0.055, 0.18, 0.025, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        tr.inputs["Color"].default_value = (0.28, 0.62, 0.055, 1.0)
        mix_s = nt.nodes.new("ShaderNodeMixShader")
        mix_s.inputs["Fac"].default_value = 0.52
        nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
        nt.links.new(tr.outputs["BSDF"], mix_s.inputs[2])
        nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
        return mat

    # High-Res Botanical Vein Texture + Organic Autumn Pigment Map!
    tc = nt.nodes.new("ShaderNodeTexCoord")
    t_vein = nt.nodes.new("ShaderNodeTexImage")
    t_vein.image = vein_img
    nt.links.new(tc.outputs["UV"], t_vein.inputs["Vector"])

    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")

    if mode == "prospect_green":
        # Explicit RGBA Color Mix using inputs[6] (A) & inputs[7] (B) -> ZERO socket ambiguity!
        mix_alb = nt.nodes.new("ShaderNodeMix"); mix_alb.data_type = "RGBA"
        mix_alb.inputs[6].default_value = (0.028, 0.145, 0.015, 1.0)  # Deep chlorophyll blade
        mix_alb.inputs[7].default_value = (0.14, 0.25, 0.038, 1.0)    # Slightly paler structural vein
        nt.links.new(t_vein.outputs["Color"], mix_alb.inputs[0])
        nt.links.new(mix_alb.outputs[2], bsdf.inputs["Base Color"])

        # Backlit PROSPECT 550nm mesophyll glow vs thick opaque dark vascular vein silhouette!
        mix_tr = nt.nodes.new("ShaderNodeMix"); mix_tr.data_type = "RGBA"
        mix_tr.inputs[6].default_value = (0.42, 0.85, 0.042, 1.0)     # Blazing luminous chlorophyll parenchyma!
        mix_tr.inputs[7].default_value = (0.022, 0.055, 0.006, 1.0)   # Thick lignified veins block backlight!
        nt.links.new(t_vein.outputs["Color"], mix_tr.inputs[0])
        nt.links.new(mix_tr.outputs[2], tr.inputs["Color"])
    else:
        t_sen = nt.nodes.new("ShaderNodeTexImage")
        t_sen.image = sen_img
        nt.links.new(tc.outputs["UV"], t_sen.inputs["Vector"])

        ramp_r = nt.nodes.new("ShaderNodeValToRGB")
        cr = ramp_r.color_ramp
        cr.elements[0].position = 0.18; cr.elements[0].color = (0.62, 0.30, 0.015, 1.0)  # Carotenoid gold
        e1 = cr.elements.new(0.55); e1.color = (0.52, 0.042, 0.010, 1.0)                 # Anthocyanin crimson
        cr.elements[-1].position = 0.90; cr.elements[-1].color = (0.20, 0.010, 0.008, 1.0)
        nt.links.new(t_sen.outputs["Color"], ramp_r.inputs["Fac"])
        nt.links.new(ramp_r.outputs["Color"], bsdf.inputs["Base Color"])

        ramp_t = nt.nodes.new("ShaderNodeValToRGB")
        ct = ramp_t.color_ramp
        ct.elements[0].position = 0.18; ct.elements[0].color = (1.0, 0.62, 0.025, 1.0)   # Glowing amber stained glass!
        e2 = ct.elements.new(0.55); e2.color = (0.94, 0.09, 0.016, 1.0)                  # Glowing ruby crimson!
        ct.elements[-1].position = 0.90; ct.elements[-1].color = (0.48, 0.018, 0.010, 1.0)
        nt.links.new(t_sen.outputs["Color"], ramp_t.inputs["Fac"])

        mix_tr = nt.nodes.new("ShaderNodeMix"); mix_tr.data_type = "RGBA"
        mix_tr.inputs[7].default_value = (0.032, 0.008, 0.003, 1.0)   # Dark silhouetted lignified veins!
        nt.links.new(t_vein.outputs["Color"], mix_tr.inputs[0])
        nt.links.new(ramp_t.outputs["Color"], mix_tr.inputs[6])
        nt.links.new(mix_tr.outputs[2], tr.inputs["Color"])

    # Satin Waxy Cuticle + Raised Vascular Vein Bump!
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["IOR"].default_value = 1.45
    bsdf.inputs["Coat Weight"].default_value = 0.35
    bsdf.inputs["Coat Roughness"].default_value = 0.38

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.48
    bump.inputs["Distance"].default_value = 0.008
    nt.links.new(t_vein.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Vein mask modulates PROSPECT backlit transmission fraction (thin lamina=68%, thick midrib=8%!)
    tr_fac = nt.nodes.new("ShaderNodeMapRange")
    tr_fac.inputs["From Min"].default_value = 0.0
    tr_fac.inputs["From Max"].default_value = 0.85
    tr_fac.inputs["To Min"].default_value = 0.68
    tr_fac.inputs["To Max"].default_value = 0.08
    tr_fac.clamp = True
    nt.links.new(t_vein.outputs["Color"], tr_fac.inputs["Value"])

    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tr_fac.outputs["Result"], mix_s.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(tr.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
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
    scene.cycles.max_bounces = 10

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.15

    world = bpy.data.worlds.new("ForestShade")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.010, 0.018, 0.012, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55

    leaf, stem, dews = build_botanical_leaf_and_dew()

    def add_area(name, loc, tgt, energy, sx, sy, color):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()
        return lo

    # Wide Golden Morning Sun Backlight underneath + Broad Cool Sky Canopy Fill overhead
    add_area("GoldenMorningBacklight", (0.0, 0.0, -2.9), (0.0, 0.0, 0.1), 760.0, 4.6, 3.4, (1.0, 0.92, 0.74))
    add_area("SkyTopKey", (-0.8, -1.2, 4.5), (0.0, 0.0, 0.1), 165.0, 6.0, 5.0, (0.86, 0.94, 1.0))

    cam_d = bpy.data.cameras.new("LeafCam")
    cam_d.lens = 68.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = 4.0
    cam_o = bpy.data.objects.new("LeafCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.28, -3.15, 2.95))
    d = Vector((-0.08, 0.02, 0.10)) - cam_o.location
    cam_o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = d.length
    scene.camera = cam_o

    return scene, leaf, stem, dews


def main():
    t0 = time.time()
    vein_p, sen_p = generate_botanical_vein_textures()
    scene, leaf, stem, dews = setup_scene()
    vein_img = bpy.data.images.load(str(vein_p))
    vein_img.colorspace_settings.name = "Non-Color"
    sen_img = bpy.data.images.load(str(sen_p))
    sen_img.colorspace_settings.name = "Non-Color"

    modes = [
        ("opaque",         False, "s13_v1_opaque.png",   "A. Opaque Diffuse CG Leaf (Zero Backlit Transmission — Dead Matte Plastic)"),
        ("uniform_trans",  False, "s13_v1_uniform.png",  "B. Uniform Translucent Acrylic (Missing Vascular Vein Opacity & Cuticle Wax)"),
        ("prospect_green", True,  "s13_v1_prospect.png", "C. Full PROSPECT Chlorophyll Biophysics (Glowing Mesophyll + Dark Veins + Dew)"),
        ("autumn_antho",   True,  "s13_v1_autumn.png",   "D. Autumn Senescence — Carotenoid Gold & Anthocyanin Crimson Backlit Leaf"),
    ]

    imgs = []
    for mode, show_dew, fname, lbl in modes:
        ts = time.time()
        mat = make_leaf_material(mode, vein_img, sen_img)
        leaf.data.materials.clear()
        leaf.data.materials.append(mat)
        stem.data.materials.clear()
        stem.data.materials.append(mat)
        for d in dews:
            d.hide_render = (not show_dew)
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (10, 14, 11))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #13 (mm-cm Botanical Biophysics) — PROSPECT Leaf Translucency & Dew (Blender OptiX)", fill=(238, 244, 240), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(18, 28, 20))
        draw.text((x + 12, y + 12), lbl, fill=(224, 238, 228), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(52, 76, 58), width=2)

    plate = OUT_DIR / "study13_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #13 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
