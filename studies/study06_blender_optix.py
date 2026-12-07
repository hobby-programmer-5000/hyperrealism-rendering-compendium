#!/usr/bin/env python3
"""
Hyperrealism Study #06 — Part 2: Blender 4.2 Cycles OPTIX Photorealistic Fluid Splash Studio
Renders the Taichi 3D MLS-MPM Coronet Crown Splash mesh in 4 physical optical regimes (512 spp + OIDN + AgX):
  A. Matte Clay Diagnostic (Pure MPM Geometry, Zero Optical Transport)
  B. Crystal Water (IOR=1.333 Glass BSDF + Refractive Shadow Caustics)
  C. Cabernet Wine (IOR=1.34 + Beer-Lambert Volumetric Ruby Absorption)
  D. Whole Milk (IOR=1.35 + True 3D Random-Walk Subsurface Scattering — Harold Edgerton Homage!)
"""
import math
import time
from pathlib import Path

import bpy
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study06")
MESH_PATH = Path("/workspace/studies/meshes_s06/crown_splash.obj")
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
    scene.cycles.max_bounces = 12
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 12
    scene.cycles.volume_bounces = 4
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True
    scene.cycles.sample_clamp_indirect = 18.0

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Blender 4.2 native AgX View Transform!
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.15

    # Dark photographic studio cyclorama world
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    wn = world.node_tree.nodes
    wn["Background"].inputs[0].default_value = (0.012, 0.014, 0.018, 1.0)
    wn["Background"].inputs[1].default_value = 0.6

    # Seamless glossy dark slate studio floor (catches mirror reflections + transmitted caustics!)
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    floor.cycles.is_caustics_receiver = True
    mat_f = bpy.data.materials.new("DarkSlateTable")
    mat_f.use_nodes = True
    bsdf_f = mat_f.node_tree.nodes["Principled BSDF"]
    bsdf_f.inputs["Base Color"].default_value = (0.045, 0.048, 0.056, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.18
    bsdf_f.inputs["IOR"].default_value = 1.52
    floor.data.materials.append(mat_f)

    # Import Taichi MPM Crown Splash Mesh (Y-up OBJ -> Blender Z-up handled automatically by wm.obj_import!)
    bpy.ops.wm.obj_import(filepath=str(MESH_PATH))
    fluid = bpy.context.selected_objects[0]
    fluid.name = "CrownSplash"
    bpy.ops.object.shade_smooth()
    fluid.cycles.is_caustics_caster = True

    # 3-Point High-Speed Strobe Photography Lighting (Edgerton Flash Setup!)
    def add_area_light(name, loc, rot_deg, energy, size_x, size_y, color=(1, 1, 1), caustic=False):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        ld.color = color
        if caustic:
            ld.cycles.is_caustics_light = True
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        return lo

    # Key strobe (high-contrast crisp specular ribbons + bright backlit transmission for ruby wine/water!)
    add_area_light("KeyBackStrobe", (-1.5, 2.6, 1.9), (58, 0, -150), 420.0, 2.2, 1.6, (1.0, 0.97, 0.94), caustic=True)
    # Cool rim strobe on right edge (sculpts thin crown wall & rim beads!)
    add_area_light("RimStrobe", (2.2, 1.6, 1.3), (68, 0, 125), 240.0, 1.2, 1.5, (0.86, 0.93, 1.0), caustic=False)
    # Soft front fill card (subtle specular reflection on front liquid meniscus)
    add_area_light("FrontFill", (0.5, -3.0, 1.7), (64, 0, 10), 65.0, 2.4, 1.2, (0.95, 0.96, 1.0), caustic=False)

    # 85mm Macro Studio Camera framed tight on the coronet splash crown!
    cam_d = bpy.data.cameras.new("MacroCam")
    cam_d.lens = 85.0
    cam_d.dof.use_dof = True
    cam_d.dof.focus_distance = 2.45
    cam_d.dof.aperture_fstop = 4.5
    cam_o = bpy.data.objects.new("MacroCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = (0.0, -2.35, 0.98)
    cam_o.rotation_euler = (math.radians(71.5), 0.0, 0.0)
    scene.camera = cam_o

    return scene, fluid, floor


def make_material(mode: str):
    mat = bpy.data.materials.new(f"Mat_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if mode == "clay":
        bsdf.inputs["Base Color"].default_value = (0.52, 0.50, 0.48, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.65
        bsdf.inputs["Specular IOR Level"].default_value = 0.15
    elif mode == "water":
        bsdf.inputs["Base Color"].default_value = (0.98, 0.995, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.008
        bsdf.inputs["IOR"].default_value = 1.333
        bsdf.inputs["Transmission Weight"].default_value = 1.0
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        vol.inputs["Color"].default_value = (0.88, 0.97, 0.99, 1.0)
        vol.inputs["Density"].default_value = 0.45
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    elif mode == "wine":
        bsdf.inputs["Base Color"].default_value = (1.0, 0.96, 0.96, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.008
        bsdf.inputs["IOR"].default_value = 1.342
        bsdf.inputs["Transmission Weight"].default_value = 1.0
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        # Luminous Cabernet Beer-Lambert spectral absorption (thin crown glows ruby, thick pool deep burgundy!)
        vol.inputs["Color"].default_value = (0.82, 0.035, 0.065, 1.0)
        vol.inputs["Density"].default_value = 2.4
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    elif mode == "milk":
        # True 3D Random-Walk Subsurface Scattering (fat globule Mie + casein scattering -> warm ivory translucency!)
        bsdf.inputs["Base Color"].default_value = (0.96, 0.945, 0.90, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.045
        bsdf.inputs["IOR"].default_value = 1.35
        bsdf.inputs["Subsurface Weight"].default_value = 1.0
        bsdf.inputs["Subsurface Scale"].default_value = 0.065
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.86, 0.62)
        bsdf.subsurface_method = "RANDOM_WALK"
        bsdf.inputs["Coat Weight"].default_value = 0.85
        bsdf.inputs["Coat Roughness"].default_value = 0.015
        bsdf.inputs["Coat IOR"].default_value = 1.35
    return mat


def main():
    t0 = time.time()
    scene, fluid, floor = setup_scene()

    modes = [
        ("clay",  "s6_v1_clay.png",  "A. Pure 3D MLS-MPM Geometry Baseline (Matte Clay, 160K Particles)"),
        ("water", "s6_v1_water.png", "B. Crystal Water (IOR=1.333 OptiX Path Tracing + Shadow Caustics)"),
        ("wine",  "s6_v1_wine.png",  "C. Cabernet Wine (IOR=1.342 + Volumetric Beer-Lambert Ruby Absorption)"),
        ("milk",  "s6_v1_milk.png",  "D. Whole Milk Coronet (True 3D Random-Walk SSS + Wet Coat — Edgerton Homage)"),
    ]

    imgs = []
    for mode, fname, lbl in modes:
        ts = time.time()
        mat = make_material(mode)
        fluid.data.materials.clear()
        fluid.data.materials.append(mat)
        # Lighter slate floor for wine/water so transmitted caustics read vividly!
        bsdf_f = floor.data.materials[0].node_tree.nodes["Principled BSDF"]
        if mode in ("water", "wine"):
            bsdf_f.inputs["Base Color"].default_value = (0.14, 0.145, 0.155, 1.0)
        else:
            bsdf_f.inputs["Base Color"].default_value = (0.042, 0.045, 0.052, 1.0)
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Build 2x2 A/B Proof Plate
    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (12, 13, 17))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #06 (cm-m) — 3D MLS-MPM Fluid Splash + Blender 4.2 Cycles OptiX Proof", fill=(238, 240, 244), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(22, 25, 32))
        draw.text((x + 12, y + 12), lbl, fill=(224, 232, 242), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(58, 65, 78), width=2)

    plate = OUT_DIR / "study06_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #06 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
