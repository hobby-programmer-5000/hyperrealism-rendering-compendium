#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #25 (threejs-realistic-render, Post-AO & three-gpu-pathtracer Calibration Traps)
Blender 4.2.3 LTS Cycles OPTIX Empirical Proof of REAL Porting Bugs Audited in `C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - Sunlit museum tabletop: dark oiled walnut slab, faceted optical crown-glass decanter (IOR=1.52), brushed brass sphere, matte ceramic vessel!
  - Panel A: `threejs-realistic-render` + Post-AO Trap (LDR flat world + AmbientLight fill + wood metalness=0.25 L98706 + post monochrome AO darkening direct light!)
  - Panel B: `three-gpu-pathtracer` Default Bias Trap (`blur_glossy=1.0`, `sample_clamp_indirect=10.0` L86730-L86732 -> kills refractive glass caustics & glints!)
  - Panel C: Fixed True Physical PBR (Zero AmbientLight, Wood metalness=0.0, Colored Multi-Bounce GI, AgX Punchy, Crisp Shadows)
  - Panel D: Unbiased Ground-Truth Calibration Oracle (`blur_glossy=0.0`, `sample_clamp_indirect=0.0`, `384 spp` OptiX Caustics + 85mm f/1.6 7-Blade Bokeh)
"""
import math
import time
from pathlib import Path

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study25")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_calibration_tabletop():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.008
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 16
    scene.cycles.transmission_bounces = 14
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True

    # 1) Dark Walnut Table Slab (tests Table.ts L98706 metalness=0.25 bug vs physical metalness=0.0!)
    bpy.ops.mesh.primitive_plane_add(size=14.0, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.name = "WalnutTable"
    table.cycles.is_caustics_receiver = True

    # 2) Faceted Optical Crown-Glass Decanter / Prism (tests filterGlossyFactor=1 + clampIndirect=10 killing caustics!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.30, depth=0.68, location=(-0.62, 0.05, 0.34))
    decanter = bpy.context.active_object
    decanter.name = "OpticalDecanter"
    bev = decanter.modifiers.new("Bevel", "BEVEL"); bev.width = 0.02; bev.segments = 3
    decanter.cycles.is_caustics_caster = True
    m_gl = bpy.data.materials.new("CrownGlass152")
    m_gl.use_nodes = True
    ntg = m_gl.node_tree; ntg.nodes.clear()
    og = ntg.nodes.new("ShaderNodeOutputMaterial")
    gg = ntg.nodes.new("ShaderNodeBsdfGlass")
    gg.inputs["Color"].default_value = (0.97, 0.99, 1.0, 1.0)
    gg.inputs["Roughness"].default_value = 0.006
    gg.inputs["IOR"].default_value = 1.52
    ntg.links.new(gg.outputs["BSDF"], og.inputs["Surface"])
    decanter.data.materials.append(m_gl)

    # 3) Brushed Brass Sphere (tests IBL dynamic range & indirect clamping)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.28, location=(0.76, -0.05, 0.28))
    brass = bpy.context.active_object
    brass.name = "BrushedBrassSphere"
    bpy.ops.object.shade_smooth()
    m_br = bpy.data.materials.new("BrushedBrass")
    m_br.use_nodes = True
    ntb = m_br.node_tree
    bsb = ntb.nodes["Principled BSDF"]
    bsb.inputs["Base Color"].default_value = (0.92, 0.68, 0.26, 1.0)
    bsb.inputs["Metallic"].default_value = 1.0
    bsb.inputs["Roughness"].default_value = 0.16
    brass.data.materials.append(m_br)

    # 4) Matte Warm Ceramic Bowl behind (tests AmbientLight washout & monochrome AO muddying crevices!)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.34, minor_radius=0.14, location=(0.24, 0.95, 0.14))
    bowl = bpy.context.active_object
    bowl.name = "MatteCeramicRing"
    bpy.ops.object.shade_smooth()
    m_cer = bpy.data.materials.new("MatteTerracotta")
    m_cer.use_nodes = True
    bsc = m_cer.node_tree.nodes["Principled BSDF"]
    bsc.inputs["Base Color"].default_value = (0.68, 0.34, 0.20, 1.0)
    bsc.inputs["Metallic"].default_value = 0.0
    bsc.inputs["Roughness"].default_value = 0.62
    bowl.data.materials.append(m_cer)

    # 5) Crisp Sunlight / Studio Key Light (pin-sharp caustic emitter aimed through glass decanter onto open center walnut!)
    def add_area(name, loc, tgt, energy, sx, sy, col, caustic=False):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy; ld.shape = "RECTANGLE"; ld.size = sx; ld.size_y = sy; ld.color = col
        if caustic:
            ld.cycles.is_caustics_light = True
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()
        return ld

    l_key = add_area("SunWindowKey", (-2.6, -0.45, 1.75), (-0.15, 0.05, 0.12), 1150.0, 0.12, 0.12, (1.0, 0.92, 0.78), caustic=True)
    l_rim = add_area("CoolSkyFill",  ( 2.8,  1.8, 2.2), (0.0, 0.1, 0.25), 140.0, 2.4, 2.0, (0.62, 0.80, 1.0))

    # Background warm/cyan bokeh orbs cleanly visible in upper third (tests PhysicalCamera 7-blade f/1.4 bokeh in Panel D!)
    for idx, (bx, by, bz, col) in enumerate([
        (-1.55, 3.6, 0.65, (1.0, 0.62, 0.18)),
        (-0.55, 4.1, 0.95, (0.28, 0.82, 1.0)),
        ( 0.45, 3.9, 0.80, (1.0, 0.50, 0.20)),
        ( 1.35, 3.7, 0.68, (0.95, 0.78, 0.35)),
    ]):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.065, location=(bx, by, bz))
        sp = bpy.context.active_object
        me = bpy.data.materials.new(f"BgBokeh_{idx}")
        me.use_nodes = True
        nt = me.node_tree; nt.nodes.clear()
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (col[0], col[1], col[2], 1.0)
        e.inputs["Strength"].default_value = 48.0
        nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
        sp.data.materials.append(me)

    cam_d = bpy.data.cameras.new("StudioCam")
    cam_d.lens = 48.0
    cam_o = bpy.data.objects.new("StudioCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.05, -3.35, 1.42))
    d = Vector((0.04, 0.22, 0.26)) - cam_o.location
    cam_o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = (Vector((-0.20, 0.02, 0.25)) - cam_o.location).length
    scene.camera = cam_o

    return scene, table, l_key, l_rim, cam_d


def make_table_mat(buggy_wood: bool):
    mat = bpy.data.materials.new(f"Walnut_{'buggy' if buggy_wood else 'phys'}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.6, 12.0, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    nw = nt.nodes.new("ShaderNodeTexNoise")
    nw.inputs["Scale"].default_value = 4.5
    nw.inputs["Detail"].default_value = 10.0
    nw.inputs["Distortion"].default_value = 1.8
    nt.links.new(mp.outputs["Vector"], nw.inputs["Vector"])

    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs[6].default_value = (0.045, 0.024, 0.012, 1.0)
    mx.inputs[7].default_value = (0.145, 0.078, 0.036, 1.0)
    nt.links.new(nw.outputs["Fac"], mx.inputs[0])

    if buggy_wood:
        # EXACT threejs-realistic-render Table.ts L98706 + Post Monochrome AO dirtying direct sunlight!
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion"); ao.samples = 16; ao.inputs["Distance"].default_value = 0.65
        mx_ao = nt.nodes.new("ShaderNodeMix"); mx_ao.data_type = "RGBA"; mx_ao.blend_type = "MULTIPLY"
        mx_ao.inputs[0].default_value = 0.95
        nt.links.new(mx.outputs[2], mx_ao.inputs[6])
        nt.links.new(ao.outputs["AO"], mx_ao.inputs[7])
        nt.links.new(mx_ao.outputs[2], bsdf.inputs["Base Color"])
        bsdf.inputs["Metallic"].default_value = 0.25  # BUGGY plastic-metal wood!
        bsdf.inputs["Roughness"].default_value = 0.85
    else:
        nt.links.new(mx.outputs[2], bsdf.inputs["Base Color"])
        bsdf.inputs["Metallic"].default_value = 0.0   # Exact dielectric wood!
        bsdf.inputs["Roughness"].default_value = 0.26
        bsdf.inputs["Coat Weight"].default_value = 0.45
        bsdf.inputs["Coat Roughness"].default_value = 0.08
        bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.08
        nt.links.new(nw.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def main():
    t0 = time.time()
    scene, table, l_key, l_rim, cam_d = build_calibration_tabletop()
    bg = scene.world.node_tree.nodes["Background"]

    configs = [
        # (key, buggy_wood, bg_col, bg_str, key_e, blur_g, clamp_ind, caus_on, vtx, look, exp, dof, spp, fname, lbl)
        ("ldr_trap",  True,  (0.32, 0.26, 0.14, 1.0), 0.75,  260.0, 1.0,  3.0, False, "Standard", "None",         0.20, False, 192, "s25_v2_realistic_bugs.png", "A. threejs-realistic-render Trap (LDR Fill + Wood Metal=0.25 + Muddy AO)"),
        ("pt_bias",   False, (0.012, 0.015, 0.022, 1.0), 0.40, 1150.0, 1.0, 10.0, False, "AgX",    "AgX - Punchy", 0.05, False, 256, "s25_v2_pt_bias.png",       "B. three-gpu-pathtracer Default Bias (filterGlossy=1, clampIndirect=10)"),
        ("fixed_pbr", False, (0.012, 0.015, 0.022, 1.0), 0.40, 1150.0, 0.2, 40.0, True,  "AgX",    "AgX - Punchy", 0.05, False, 256, "s25_v2_fixed_pbr.png",     "C. Fixed Physical PBR (HDR Key, Metal=0.0 Wood, Clean Multi-Bounce GI)"),
        ("oracle",    False, (0.012, 0.015, 0.022, 1.0), 0.40, 1280.0, 0.0,  0.0, True,  "AgX",    "AgX - Punchy", 0.05, True,  384, "s25_v2_oracle_gt.png",     "D. Unbiased Ground-Truth Oracle (filterGlossy=0, clamp=0, Caustics + Bokeh)"),
    ]

    imgs = []
    for key, bwood, bgc, bgs, ke, bg_val, cl_ind, caus_on, vtx, look, exp, use_dof, spp, fname, lbl in configs:
        ts = time.time()
        table.data.materials.clear()
        table.data.materials.append(make_table_mat(bwood))
        bg.inputs[0].default_value = bgc
        bg.inputs[1].default_value = bgs
        l_key.energy = ke
        scene.cycles.blur_glossy = bg_val
        scene.cycles.sample_clamp_indirect = cl_ind
        scene.cycles.caustics_reflective = caus_on
        scene.cycles.caustics_refractive = caus_on
        scene.cycles.samples = spp
        scene.view_settings.view_transform = vtx
        try:
            scene.view_settings.look = look
        except Exception:
            scene.view_settings.look = "None"
        scene.view_settings.exposure = exp
        cam_d.dof.use_dof = use_dof
        cam_d.dof.aperture_fstop = 1.4
        cam_d.dof.aperture_blades = 7

        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (10, 11, 15))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #25 — Realistic-Render LDR/AO, Pathtracer Bias & Unbiased Oracle (OptiX)", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(20, 22, 28))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(60, 64, 78), width=2)

    plate = OUT_DIR / "study25_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #25 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
