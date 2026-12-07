#!/usr/bin/env python3
"""
Hyperrealism Study #11 (cm Surface History, Metals & Thermal Blackbody) — RunPod RTX 4090 Blender 4.2 Cycles OPTIX
Demonstrates the "Imperfection & History Law" of Hyperrealism on a Precision-Machined Hero Gear/Turbine Ring Assembly:
  A. Clean Isotropic CG Chrome Baseline (Uniform Mirror — Instantly Screams Fake CG!)
  B. Radial Brushed Anisotropic Titanium & Gold (Anisotropic=0.86 + Micro-Scratches + Fingerprint Oil Roughness!)
  C. Crevice-Aware Oxidized Bronze & Verdigris Patina (True Ambient-Occlusion Driven Copper Carbonate in Recesses + Worn Gold Edges!)
  D. Forged Red-Hot Steel Thermal Blackbody Incandescence (1050K-2450K Physical Blackbody + Cracked Dark Iron Mill-Scale Crust!)
"""
import math
import time
from pathlib import Path

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study11")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_machined_gear_assembly():
    """Build a crisp high-detail machined mechanical bevel gear & chamfered bearing ring (shows crevices, edges & radial lathe faces!)."""
    objs = []

    # 1) Main Chamfered Bearing Ring (shows radial lathe anisotropy & beveled edge wear!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=0.85, depth=0.32, location=(0, 0, 0.16))
    ring = bpy.context.active_object
    ring.name = "MainRing"
    bpy.ops.object.shade_smooth()
    # Cut inner bore via Boolean
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.44, depth=0.60, location=(0, 0, 0.16))
    bore = bpy.context.active_object
    b_mod = ring.modifiers.new("Bore", "BOOLEAN")
    b_mod.operation = "DIFFERENCE"
    b_mod.object = bore
    bpy.context.view_layer.objects.active = ring
    bpy.ops.object.modifier_apply(modifier="Bore")
    bpy.data.objects.remove(bore, do_unlink=True)
    bev = ring.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.025
    bev.segments = 4
    objs.append(ring)

    # 2) 18 Precision Machined Gear Teeth arranged around outer perimeter (creates deep AO crevices for verdigris & glowing iron core!)
    for i in range(18):
        a = i * 2.0 * math.pi / 18.0
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.90 * math.cos(a), 0.90 * math.sin(a), 0.15))
        t = bpy.context.active_object
        t.scale = (0.14, 0.085, 0.13)
        t.rotation_euler = (0.0, 0.0, a)
        b = t.modifiers.new("Bevel", "BEVEL")
        b.width = 0.015
        b.segments = 3
        objs.append(t)

    # 3) Upper Stepped Machined Hub & 6 Recessed Socket Bolts
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.62, depth=0.14, location=(0, 0, 0.38))
    hub = bpy.context.active_object
    b_h = hub.modifiers.new("Bevel", "BEVEL")
    b_h.width = 0.018
    b_h.segments = 4
    objs.append(hub)

    for i in range(6):
        a = i * 2.0 * math.pi / 6.0 + 0.25
        bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.068, depth=0.12, location=(0.51 * math.cos(a), 0.51 * math.sin(a), 0.44))
        bolt = bpy.context.active_object
        b_b = bolt.modifiers.new("Bevel", "BEVEL")
        b_b.width = 0.008
        b_b.segments = 2
        objs.append(bolt)

    # 4) Center Precision Sphere Ball Bearing (hero curved specular/patina/glow test!)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=0.34, location=(0.0, 0.0, 0.54))
    ball = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    objs.append(ball)

    # Join all into one hero assembly object (so Ambient Occlusion & Object Coordinates span seamlessly!)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = ring
    bpy.ops.object.join()
    hero = bpy.context.active_object
    hero.name = "HeroMechanism"
    # Apply bevels & smooth shading cleanly
    bpy.ops.object.shade_smooth()
    return hero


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
    scene.view_settings.exposure = 0.05

    world = bpy.data.worlds.new("ForgeStudio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.014, 0.016, 0.022, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.50

    # Rough cast-iron anvil / dark workshop bench
    bpy.ops.mesh.primitive_plane_add(size=16.0, location=(0, 0, 0))
    floor = bpy.context.active_object
    mf = bpy.data.materials.new("AnvilBench")
    mf.use_nodes = True
    nt = mf.node_tree
    bsdf_f = nt.nodes["Principled BSDF"]
    bsdf_f.inputs["Base Color"].default_value = (0.032, 0.034, 0.038, 1.0)
    bsdf_f.inputs["Metallic"].default_value = 0.35
    bsdf_f.inputs["Roughness"].default_value = 0.36
    nf = nt.nodes.new("ShaderNodeTexNoise")
    nf.inputs["Scale"].default_value = 18.0
    nf.inputs["Detail"].default_value = 10.0
    bf = nt.nodes.new("ShaderNodeBump")
    bf.inputs["Strength"].default_value = 0.18
    nt.links.new(nf.outputs["Fac"], bf.inputs["Height"])
    nt.links.new(bf.outputs["Normal"], bsdf_f.inputs["Normal"])
    floor.data.materials.append(mf)

    hero = build_machined_gear_assembly()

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

    l_key = add_area("KeySoftbox",  (-2.5, -2.0, 2.6), (0, 0, 0.35), 240.0, 1.8, 1.2, (1.0, 0.96, 0.91))
    l_rim = add_area("CoolRimStrip",( 2.6,  1.8, 1.8), (0, 0, 0.35), 185.0, 0.8, 2.2, (0.80, 0.90, 1.0))
    l_top = add_area("TopStrip",    ( 0.0, -0.4, 3.6), (0, 0, 0.35),  75.0, 2.4, 0.6, (0.96, 0.97, 1.0))

    cam_d = bpy.data.cameras.new("ProductCam")
    cam_d.lens = 85.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = 4.0
    cam_o = bpy.data.objects.new("ProductCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((1.75, -2.65, 1.72))
    d = Vector((0.0, 0.0, 0.30)) - cam_o.location
    cam_o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = d.length
    scene.camera = cam_o

    return scene, hero, (l_key, l_rim, l_top)


def make_metal_material(mode: str):
    mat = bpy.data.materials.new(f"Metal_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexCoord")

    if mode == "clean_cg":
        # Sterile CG Chrome (zero wear, zero anisotropy, uniform roughness -> textbook fake CG!)
        bsdf.inputs["Base Color"].default_value = (0.86, 0.72, 0.42, 1.0)
        bsdf.inputs["Metallic"].default_value = 1.0
        bsdf.inputs["Roughness"].default_value = 0.08
    elif mode == "brushed":
        # Real Radial Lathe-Brushed Champagne Titanium/Bronze + Fingerprints + Micro-Scratches!
        bsdf.inputs["Base Color"].default_value = (0.76, 0.64, 0.48, 1.0)
        bsdf.inputs["Metallic"].default_value = 1.0
        bsdf.inputs["Anisotropic"].default_value = 0.86
        # Radial tangent via Radial Z!
        tan = nt.nodes.new("ShaderNodeTangent")
        tan.direction_type = "RADIAL"
        tan.axis = "Z"
        nt.links.new(tan.outputs["Tangent"], bsdf.inputs["Tangent"])

        # Micro-lathe concentric rings + smudged oil roughness variation
        w_rad = nt.nodes.new("ShaderNodeTexWave")
        w_rad.wave_type = "RINGS"
        w_rad.rings_direction = "Z"
        w_rad.inputs["Scale"].default_value = 48.0
        w_rad.inputs["Detail"].default_value = 8.0
        w_rad.inputs["Distortion"].default_value = 1.2
        nt.links.new(tc.outputs["Object"], w_rad.inputs["Vector"])

        n_oil = nt.nodes.new("ShaderNodeTexNoise")
        n_oil.inputs["Scale"].default_value = 4.2
        n_oil.inputs["Detail"].default_value = 6.0
        nt.links.new(tc.outputs["Object"], n_oil.inputs["Vector"])

        rmap = nt.nodes.new("ShaderNodeMapRange")
        rmap.inputs["From Min"].default_value = 0.25
        rmap.inputs["From Max"].default_value = 0.78
        rmap.inputs["To Min"].default_value = 0.14
        rmap.inputs["To Max"].default_value = 0.44
        rmap.clamp = True
        nt.links.new(n_oil.outputs["Fac"], rmap.inputs["Value"])
        nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.16
        bump.inputs["Distance"].default_value = 0.002
        nt.links.new(w_rad.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    elif mode == "patina":
        # Crevice-Aware Ancient Oxidized Bronze & Verdigris Copper-Carbonate Patina!
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 0.24

        n_pat = nt.nodes.new("ShaderNodeTexNoise")
        n_pat.inputs["Scale"].default_value = 9.5
        n_pat.inputs["Detail"].default_value = 12.0
        n_pat.inputs["Roughness"].default_value = 0.68
        nt.links.new(tc.outputs["Object"], n_pat.inputs["Vector"])

        # Crevice mask = (1 - AO) boosted by organic oxidation noise -> matte teal verdigris sits INSIDE recesses!
        inv_ao = nt.nodes.new("ShaderNodeMath"); inv_ao.operation = "SUBTRACT"
        inv_ao.inputs[0].default_value = 1.0
        nt.links.new(ao.outputs["AO"], inv_ao.inputs[1])

        mul_p = nt.nodes.new("ShaderNodeMath"); mul_p.operation = "MULTIPLY"
        nt.links.new(inv_ao.outputs["Value"], mul_p.inputs[0])
        nt.links.new(n_pat.outputs["Fac"], mul_p.inputs[1])

        pat_mask = nt.nodes.new("ShaderNodeMapRange")
        pat_mask.inputs["From Min"].default_value = 0.08
        pat_mask.inputs["From Max"].default_value = 0.36
        pat_mask.clamp = True
        nt.links.new(mul_p.outputs["Value"], pat_mask.inputs["Value"])

        # Base Color: worn antique bronze metal -> chalky malachite-turquoise verdigris oxide in crevices!
        mix_c = nt.nodes.new("ShaderNodeMix"); mix_c.data_type = "RGBA"
        mix_c.inputs["A"].default_value = (0.56, 0.38, 0.20, 1.0)  # Burnished bronze edges
        mix_c.inputs["B"].default_value = (0.14, 0.42, 0.34, 1.0)  # Malachite/verdigris patina
        nt.links.new(pat_mask.outputs["Result"], mix_c.inputs["Factor"])
        nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])

        # Metallic drops from 1.0 (bare bronze) -> 0.0 (dielectric mineral oxide crust!)
        inv_m = nt.nodes.new("ShaderNodeMath"); inv_m.operation = "SUBTRACT"
        inv_m.inputs[0].default_value = 1.0
        nt.links.new(pat_mask.outputs["Result"], inv_m.inputs[1])
        nt.links.new(inv_m.outputs["Value"], bsdf.inputs["Metallic"])

        # Roughness rises from 0.22 (polished worn ridges) -> 0.88 (chalky patina crust!)
        rm = nt.nodes.new("ShaderNodeMapRange")
        rm.inputs["To Min"].default_value = 0.22
        rm.inputs["To Max"].default_value = 0.88
        nt.links.new(pat_mask.outputs["Result"], rm.inputs["Value"])
        nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.48
        bump.inputs["Distance"].default_value = 0.008
        nt.links.new(n_pat.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    elif mode == "blackbody":
        # Forged Cherry-Red / White-Hot Steel (1000K-2200K Physical Blackbody + Organic Cracked Dark Iron Mill-Scale Crust!)
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 0.30

        # Domain-warped organic cooling mill-scale crust (NO regular geometric Voronoi polygons!)
        n_warp = nt.nodes.new("ShaderNodeTexNoise")
        n_warp.inputs["Scale"].default_value = 7.5
        n_warp.inputs["Detail"].default_value = 10.0
        n_warp.inputs["Roughness"].default_value = 0.70
        nt.links.new(tc.outputs["Object"], n_warp.inputs["Vector"])

        warp_vec = nt.nodes.new("ShaderNodeMix"); warp_vec.data_type = "VECTOR"
        warp_vec.inputs["Factor"].default_value = 0.24
        nt.links.new(tc.outputs["Object"], warp_vec.inputs["A"])
        nt.links.new(n_warp.outputs["Color"], warp_vec.inputs["B"])

        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "DISTANCE_TO_EDGE"
        vor.inputs["Scale"].default_value = 18.0
        nt.links.new(warp_vec.outputs["Result"], vor.inputs["Vector"])

        n_heat = nt.nodes.new("ShaderNodeTexNoise")
        n_heat.inputs["Scale"].default_value = 2.8
        n_heat.inputs["Detail"].default_value = 10.0
        n_heat.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], n_heat.inputs["Vector"])

        # Thick dark iron crust flakes sit cool (dark charcoal) on outer exposed faces;
        # deep recessed crevices & thin jagged hairline cracks blaze 1400K-2200K molten orange-gold!
        inv_ao = nt.nodes.new("ShaderNodeMath"); inv_ao.operation = "SUBTRACT"
        inv_ao.inputs[0].default_value = 1.0
        nt.links.new(ao.outputs["AO"], inv_ao.inputs[1])

        crack_hot = nt.nodes.new("ShaderNodeMapRange")
        crack_hot.inputs["From Min"].default_value = 0.0
        crack_hot.inputs["From Max"].default_value = 0.055
        crack_hot.inputs["To Min"].default_value = 0.45
        crack_hot.inputs["To Max"].default_value = 0.0
        crack_hot.clamp = True
        nt.links.new(vor.outputs["Distance"], crack_hot.inputs["Value"])

        # Combine core crevice heat + organic thermal mottle + razor-thin scale cracks
        heat_base = nt.nodes.new("ShaderNodeMath"); heat_base.operation = "MULTIPLY_ADD"
        heat_base.inputs[1].default_value = 0.72
        nt.links.new(inv_ao.outputs["Value"], heat_base.inputs[0])
        nt.links.new(crack_hot.outputs["Result"], heat_base.inputs[2])

        heat_mod = nt.nodes.new("ShaderNodeMath"); heat_mod.operation = "MULTIPLY"
        nt.links.new(heat_base.outputs["Value"], heat_mod.inputs[0])
        m_n = nt.nodes.new("ShaderNodeMapRange")
        m_n.inputs["From Min"].default_value = 0.25
        m_n.inputs["From Max"].default_value = 0.78
        m_n.inputs["To Min"].default_value = 0.28
        m_n.inputs["To Max"].default_value = 1.25
        m_n.clamp = True
        nt.links.new(n_heat.outputs["Fac"], m_n.inputs["Value"])
        nt.links.new(m_n.outputs["Result"], heat_mod.inputs[1])

        # Exact Planckian Blackbody Temperature: 850K dark cherry -> 1550K glowing orange -> 2250K incandescent gold!
        temp_map = nt.nodes.new("ShaderNodeMapRange")
        temp_map.inputs["From Min"].default_value = 0.08
        temp_map.inputs["From Max"].default_value = 0.92
        temp_map.inputs["To Min"].default_value = 850.0
        temp_map.inputs["To Max"].default_value = 2250.0
        temp_map.clamp = True
        nt.links.new(heat_mod.outputs["Value"], temp_map.inputs["Value"])

        bb = nt.nodes.new("ShaderNodeBlackbody")
        nt.links.new(temp_map.outputs["Result"], bb.inputs["Temperature"])

        # Stefan-Boltzmann T^4 falloff: cooled mill-scale plates emit ~0.0 (dark forged steel!), hot crevices blaze 9.5!
        em_str = nt.nodes.new("ShaderNodeMapRange")
        em_str.inputs["From Min"].default_value = 0.16
        em_str.inputs["From Max"].default_value = 0.92
        em_str.inputs["To Min"].default_value = 0.0
        em_str.inputs["To Max"].default_value = 9.5
        em_str.interpolation_type = "SMOOTHERSTEP"
        em_str.clamp = True
        nt.links.new(heat_mod.outputs["Value"], em_str.inputs["Value"])

        bsdf.inputs["Base Color"].default_value = (0.042, 0.040, 0.046, 1.0)  # Dark charred forged iron oxide
        bsdf.inputs["Metallic"].default_value = 0.62
        bsdf.inputs["Roughness"].default_value = 0.54
        nt.links.new(bb.outputs["Color"], bsdf.inputs["Emission Color"])
        nt.links.new(em_str.outputs["Result"], bsdf.inputs["Emission Strength"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.55
        bump.inputs["Distance"].default_value = 0.008
        nt.links.new(n_warp.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def main():
    t0 = time.time()
    scene, hero, lights = setup_scene()

    modes = [
        ("clean_cg",  1.0,  0.05, "s11_v1_clean_cg.png",  "A. Sterile CG Chrome Baseline (Uniform Isotropic Mirror — Fake CG Tell)"),
        ("brushed",   1.0,  0.05, "s11_v1_brushed.png",   "B. Radial Lathe Anisotropic Titanium/Bronze (Aniso=0.86 + Fingerprints)"),
        ("patina",    1.0,  0.10, "s11_v1_patina.png",    "C. Crevice-Aware Oxidized Bronze & Malachite Verdigris Patina (AO-Driven)"),
        ("blackbody", 0.18, -0.35,"s11_v1_blackbody.png", "D. Forged Steel Thermal Blackbody (950K-2550K Planckian Glow + Mill Scale)"),
    ]

    base_energies = [l.data.energy for l in lights]
    imgs = []
    for mode, l_scale, exp, fname, lbl in modes:
        ts = time.time()
        hero.data.materials.clear()
        hero.data.materials.append(make_metal_material(mode))
        for l, e0 in zip(lights, base_energies):
            l.data.energy = e0 * l_scale
        scene.view_settings.exposure = exp
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (12, 13, 17))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #11 (cm Metals & Aging) — Anisotropy, Verdigris Patina & Planckian Blackbody (OptiX)", fill=(238, 240, 244), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(22, 25, 32))
        draw.text((x + 12, y + 12), lbl, fill=(224, 232, 242), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(58, 65, 78), width=2)

    plate = OUT_DIR / "study11_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #11 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
