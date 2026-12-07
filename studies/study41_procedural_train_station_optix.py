#!/usr/bin/env python3
"""Study #41: X Field-Study Applied — Procedural Commuter Train Station & Speeding Express (Blender 4.2 Cycles OptiX).

Applies verified X community Blender 5.x / Cycles breakthroughs (@ai_funss, @Nkondo_funtech, @DemNikoArt):
  - Pure procedural Blender shader nodes for weathered brushed stainless steel, damp concrete, oxidized gantries
  - Explicit texture separation: crisp high-res Pillow bitmap ONLY for bilingual platform signage & LED boards
  - True 3D Cycles shutter motion blur on the speeding express train while platform & signage stay tack-sharp
  - Low-angle golden-hour volumetric sunbeams through canopy + Shibuya-style wet night emissive energy balance
  - Post-render physical anamorphic horizontal streak & rainbow optical lens flare + 2x2 A/B verification plate
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Vector
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = Path(os.environ.get("STUDY41_OUT", "/workspace/outputs/study41"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_station_signage_textures() -> tuple[Path, Path]:
    """Generate crisp high-res bitmap textures ONLY for signage/LED boards (procedural nodes handle all wear)."""
    sign_path = OUT_DIR / "station_sign_crisp.png"
    led_path = OUT_DIR / "led_departure_board.png"

    # 1. Illuminated hanging platform sign (2048x512)
    w, h = 2048, 512
    im = Image.new("RGB", (w, h), (236, 240, 245))
    dr = ImageDraw.Draw(im)
    # Green express rail line stripe + station code badge
    dr.rectangle([0, 380, w, 468], fill=(18, 126, 68))
    dr.rectangle([0, 0, w, 34], fill=(22, 34, 52))
    dr.rounded_rectangle([92, 92, 330, 326], radius=24, fill=(18, 126, 68), outline=(14, 72, 42), width=8)
    try:
        f_code = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 118)
        f_big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 132)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 54)
        f_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except Exception:
        f_code = f_big = f_sub = f_sm = ImageFont.load_default()

    dr.text((126, 138), "JY", fill=(250, 252, 255), font=f_code)
    dr.text((390, 88), "SHIBUYA", fill=(18, 26, 38), font=f_big)
    dr.text((396, 246), "TRACK 2  ·  RAPID EXPRESS", fill=(45, 62, 82), font=f_sub)
    dr.text((1560, 126), "02", fill=(18, 126, 68), font=f_big)
    dr.text((1520, 272), "PLATFORM", fill=(45, 62, 82), font=f_sm)
    dr.text((120, 396), "<- HARAJUKU", fill=(245, 250, 248), font=f_sub)
    dr.text((1520, 396), "EBISU ->", fill=(245, 250, 248), font=f_sub)
    im.save(sign_path)

    # 2. High-contrast amber/emerald LED departure matrix board (1024x320)
    lw, lh = 1024, 320
    lim = Image.new("RGB", (lw, lh), (10, 12, 16))
    ldr = ImageDraw.Draw(lim)
    ldr.rectangle([8, 8, lw - 8, lh - 8], outline=(48, 56, 68), width=6)
    ldr.rectangle([28, 28, 280, 114], fill=(196, 36, 28))
    ldr.text((48, 44), "EXPRESS", fill=(255, 245, 235), font=f_sub)
    ldr.text((312, 44), "07:42  TOKYO", fill=(255, 184, 52), font=f_sub)
    ldr.rectangle([28, 138, 280, 214], fill=(24, 134, 72))
    ldr.text((58, 152), "LOCAL", fill=(245, 255, 248), font=f_sub)
    ldr.text((312, 152), "07:47  SHINJUKU", fill=(92, 238, 148), font=f_sub)
    ldr.text((34, 242), "STAND BEHIND YELLOW LINE · APPROACHING", fill=(255, 166, 48), font=f_sm)
    # Subtle LED dot-matrix pixel grid lines
    for y in range(0, lh, 6):
        ldr.line([(0, y), (lw, y)], fill=(6, 8, 10), width=1)
    lim.save(led_path)
    return sign_path, led_path


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(samples: int = 256, w: int = 960, h: int = 540, motion_blur: bool = False) -> None:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.015
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 4
    sc.cycles.transmission_bounces = 6
    sc.cycles.volume_bounces = 2
    sc.cycles.transparent_max_bounces = 8

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = True
    sc.cycles.device = "GPU"

    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.use_motion_blur = motion_blur
    sc.render.motion_blur_shutter = 0.55 if motion_blur else 0.0

    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Punchy"
    except Exception:
        sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0


def build_procedural_concrete_mat(name: str, wet_night: bool, sterile: bool) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])

    if sterile:
        bsdf.inputs["Base Color"].default_value = (0.34, 0.35, 0.37, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.65
        return mat

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.55
    n_macro.inputs["Detail"].default_value = 8.0
    n_macro.inputs["Roughness"].default_value = 0.62
    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])

    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 18.0
    n_micro.inputs["Detail"].default_value = 10.0
    n_micro.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], n_micro.inputs["Vector"])

    # Slab expansion joints via Brick texture
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 0.65
    brick.inputs["Mortar Size"].default_value = 0.014
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Color1"].default_value = (0.18, 0.19, 0.20, 1.0)
    brick.inputs["Color2"].default_value = (0.24, 0.24, 0.23, 1.0)
    brick.inputs["Mortar"].default_value = (0.04, 0.04, 0.045, 1.0)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])

    # Wet puddle mask (darkened porous concrete + mirror-low roughness in puddles!)
    ramp_wet = nt.nodes.new("ShaderNodeValToRGB")
    ramp_wet.color_ramp.elements[0].position = 0.42 if wet_night else 0.56
    ramp_wet.color_ramp.elements[1].position = 0.58 if wet_night else 0.72
    nt.links.new(n_macro.outputs["Fac"], ramp_wet.inputs["Fac"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    nt.links.new(ramp_wet.outputs["Color"], mix_col.inputs[0])
    nt.links.new(brick.outputs["Color"], mix_col.inputs[6])
    mix_col.inputs[7].default_value = (0.045, 0.050, 0.058, 1.0) if wet_night else (0.09, 0.095, 0.105, 1.0)
    nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = 0.68 if not wet_night else 0.36
    map_r.inputs["To Max"].default_value = 0.05 if wet_night else 0.12
    nt.links.new(ramp_wet.outputs["Color"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(n_micro.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_procedural_brushed_steel_mat(name: str, stripe_col: tuple[float, float, float], sterile: bool) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])

    if sterile:
        bsdf.inputs["Base Color"].default_value = (0.68, 0.70, 0.73, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.35
        bsdf.inputs["Roughness"].default_value = 0.45
        return mat

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.5, 42.0, 12.0)  # Horizontal brushed grain along train length!
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 12.0
    noise.inputs["Detail"].default_value = 8.0
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Horizontal livery stripe band around mid-body z in [-0.18, 0.14]
    gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = -0.22
    lt = nt.nodes.new("ShaderNodeMath"); lt.operation = "LESS_THAN"
    lt.inputs[1].default_value = 0.12
    nt.links.new(sep.outputs["Z"], gt.inputs[0])
    nt.links.new(sep.outputs["Z"], lt.inputs[0])
    band = nt.nodes.new("ShaderNodeMath"); band.operation = "MULTIPLY"
    nt.links.new(gt.outputs["Value"], band.inputs[0])
    nt.links.new(lt.outputs["Value"], band.inputs[1])

    mix_c = nt.nodes.new("ShaderNodeMix"); mix_c.data_type = "RGBA"
    nt.links.new(band.outputs["Value"], mix_c.inputs[0])
    mix_c.inputs[6].default_value = (0.62, 0.65, 0.69, 1.0)
    mix_c.inputs[7].default_value = (*stripe_col, 1.0)
    nt.links.new(mix_c.outputs[2], bsdf.inputs["Base Color"])

    mix_m = nt.nodes.new("ShaderNodeMapRange")
    mix_m.inputs["To Min"].default_value = 0.92
    mix_m.inputs["To Max"].default_value = 0.25
    nt.links.new(band.outputs["Value"], mix_m.inputs["Value"])
    nt.links.new(mix_m.outputs["Result"], bsdf.inputs["Metallic"])

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = 0.14
    map_r.inputs["To Max"].default_value = 0.34
    nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Coat Weight"].default_value = 0.45
    bsdf.inputs["Coat Roughness"].default_value = 0.08

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_oxidized_steel_mat(name: str, sterile: bool) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    if sterile:
        bsdf.inputs["Base Color"].default_value = (0.28, 0.30, 0.32, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
        return mat
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 3.8; n1.inputs["Detail"].default_value = 9.0
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    mix_c = nt.nodes.new("ShaderNodeMix"); mix_c.data_type = "RGBA"
    nt.links.new(n1.outputs["Fac"], mix_c.inputs[0])
    mix_c.inputs[6].default_value = (0.09, 0.11, 0.13, 1.0)
    mix_c.inputs[7].default_value = (0.26, 0.14, 0.07, 1.0)  # Subtle weathered iron oxide rust
    nt.links.new(mix_c.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.78
    bsdf.inputs["Roughness"].default_value = 0.48
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.15
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_emissive_sign_mat(name: str, img_path: Path, strength: float, sterile: bool) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    if sterile:
        bsdf.inputs["Base Color"].default_value = (0.75, 0.77, 0.80, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.4
        return mat
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(img_path))
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = strength
    bsdf.inputs["Roughness"].default_value = 0.16
    bsdf.inputs["Coat Weight"].default_value = 0.5
    return mat


def build_simple_mat(name: str, col: tuple[float, float, float], rough: float = 0.5, metal: float = 0.0, emit: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*col, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emit > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*col, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit
    return mat


def add_box(name: str, loc: tuple[float, float, float], scale: tuple[float, float, float], mat: bpy.types.Material, bevel: float = 0.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    return obj


def add_textured_plane(name: str, loc: tuple[float, float, float], rot: tuple[float, float, float], sx: float, sy: float, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sy, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    return obj


def build_station_and_train(regime: str, sign_path: Path, led_path: Path) -> None:
    """Build detailed commuter platform, steel canopy, overhead catenary, signage & speeding express train."""
    clear_scene()
    sterile = (regime == "A_sterile")
    wet_night = (regime == "D_night_hero")
    use_mblur = regime in ("C_motion_vol", "D_night_hero")
    use_vol = regime in ("C_motion_vol", "D_night_hero")

    configure_cycles(samples=224 if not sterile else 96, w=960, h=540, motion_blur=use_mblur)

    m_conc = build_procedural_concrete_mat("Concrete", wet_night=wet_night, sterile=sterile)
    m_steel = build_oxidized_steel_mat("GantrySteel", sterile=sterile)
    m_train = build_procedural_brushed_steel_mat("TrainSteel", (0.06, 0.42, 0.22), sterile=sterile)
    m_yellow = build_simple_mat("TactileYellow", (0.86, 0.64, 0.04), rough=0.52 if not wet_night else 0.24)
    m_ballast = build_simple_mat("Ballast", (0.11, 0.10, 0.095), rough=0.92)
    m_rail = build_simple_mat("RailSteel", (0.55, 0.56, 0.58), rough=0.22, metal=0.95)
    m_glass = build_simple_mat("TrainGlass", (0.02, 0.03, 0.05), rough=0.04, metal=0.15)
    m_cabin = build_simple_mat("CabinGlow", (1.0, 0.88, 0.68), rough=0.2, emit=12.0 if wet_night else 4.5)
    m_headlight = build_simple_mat("Headlight", (1.0, 0.94, 0.82), rough=0.05, emit=85.0 if wet_night else 45.0)
    m_tube = build_simple_mat("Fluorescent", (0.94, 0.97, 1.0), rough=0.1, emit=28.0 if wet_night else 8.0)
    m_sign = build_emissive_sign_mat("StationSign", sign_path, strength=5.5 if wet_night else 2.2, sterile=sterile)
    m_led = build_emissive_sign_mat("LedBoard", led_path, strength=9.5 if wet_night else 3.8, sterile=sterile)
    m_red_tail = build_simple_mat("SignalRed", (1.0, 0.12, 0.06), rough=0.1, emit=26.0)

    # 1. Platform deck (x in [-4.5, 0.0], y in [-18, 46], top z = 1.05) + beveled safety coping
    add_box("PlatformDeck", (-2.4, 14.0, 0.52), (4.8, 70.0, 1.04), m_conc, bevel=0.025 if not sterile else 0.0)
    add_box("TactileStrip", (-0.62, 14.0, 1.048), (0.34, 68.0, 0.016), m_yellow)
    if not sterile:
        # Raised tactile warning blocks along safety strip
        bm = bmesh.new()
        for iy in range(-12, 42):
            for ox in (-0.70, -0.54):
                m = Vector((ox, iy * 0.65, 1.060))
                bmesh.ops.create_cube(bm, size=0.07, matrix=Euler((0, 0, 0)).to_matrix().to_4x4())
                for v in bm.verts[-8:]:
                    v.co.z *= 0.25
                    v.co += m
        me = bpy.data.meshes.new("TactileStuds")
        bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new("TactileStuds", me)
        ob.data.materials.append(m_yellow)
        bpy.context.collection.objects.link(ob)

    # 2. Track bed, wooden sleepers & twin polished steel rails (x in [0.0, 4.4], z = 0.0)
    add_box("TrackBed", (3.2, 14.0, -0.15), (9.5, 74.0, 0.30), m_ballast)
    add_box("RailLeft", (0.98, 14.0, 0.08), (0.07, 72.0, 0.14), m_rail)
    add_box("RailRight", (2.42, 14.0, 0.08), (0.07, 72.0, 0.14), m_rail)
    add_box("FarWall", (6.8, 14.0, 2.2), (0.5, 72.0, 4.8), m_conc)
    for iy in range(-16, 48):
        add_box(f"Sleeper_{iy}", (1.70, iy * 0.72, 0.02), (2.25, 0.22, 0.10), m_steel)

    # 3. Slanted steel canopy, I-beam pillars, overhead catenary gantries & fluorescent light tubes
    add_box("CanopyRoof", (-2.6, 14.0, 4.72), (5.6, 66.0, 0.16), m_steel)
    for py in (-4.0, 3.5, 11.0, 18.5, 26.0, 33.5):
        add_box(f"Pillar_{py}", (-2.85, py, 2.85), (0.28, 0.28, 3.70), m_steel, bevel=0.015 if not sterile else 0.0)
        add_box(f"RoofRib_{py}", (-2.4, py, 4.55), (5.4, 0.16, 0.22), m_steel)
        # Overhead catenary portal beam across tracks
        add_box(f"CatenaryBeam_{py}", (1.9, py, 5.25), (9.6, 0.14, 0.20), m_steel)
        add_box(f"FarPost_{py}", (6.45, py, 2.75), (0.24, 0.24, 5.20), m_steel)
        # Platform overhead fluorescent tube
        add_box(f"Tube_{py}", (-1.45, py + 1.8, 4.56), (0.12, 2.4, 0.06), m_tube)

    # Twin overhead copper/steel catenary contact wires
    add_box("WireContact", (1.70, 14.0, 4.78), (0.025, 70.0, 0.025), m_rail)
    add_box("WireMessenger", (1.70, 14.0, 5.06), (0.020, 70.0, 0.020), m_rail)

    # 4. Crisp illuminated hanging Station Sign & LED Departure Board!
    add_box("SignFrame", (-1.55, 6.4, 3.68), (1.76, 0.12, 0.48), m_steel, bevel=0.01)
    add_textured_plane("StationSignFront", (-1.55, 6.33, 3.68), (math.radians(90), 0.0, 0.0), 1.70, 0.42, m_sign)
    add_box("SignHangerL", (-2.20, 6.4, 4.22), (0.04, 0.04, 0.65), m_steel)
    add_box("SignHangerR", (-0.90, 6.4, 4.22), (0.04, 0.04, 0.65), m_steel)

    add_box("LedHousing", (-1.55, 11.4, 3.55), (1.42, 0.16, 0.48), m_steel, bevel=0.01)
    add_textured_plane("LedBoardFront", (-1.55, 11.31, 3.55), (math.radians(90), 0.0, 0.0), 1.36, 0.42, m_led)
    # Signal beacon down track
    add_box("SignalPost", (3.65, 22.0, 2.1), (0.14, 0.14, 4.2), m_steel)
    add_box("SignalHead", (3.55, 21.85, 3.55), (0.28, 0.24, 0.72), m_steel)
    add_box("SignalLight", (3.55, 21.70, 3.72), (0.16, 0.05, 0.16), m_red_tail)

    # 5. Speeding Express Commuter Train (3 articulated cars grouped under parent Empty for true 3D motion blur!)
    train_root = bpy.data.objects.new("ExpressTrainRoot", None)
    bpy.context.collection.objects.link(train_root)
    train_root.location = (1.70, 12.2, 1.98)

    for car_idx in range(3):
        cy = car_idx * 14.6
        # Car body with beveled roof profile
        car = add_box(f"TrainCar_{car_idx}", (1.70, 12.2 + cy, 1.98), (2.78, 14.1, 3.12), m_train, bevel=0.14)
        car.parent = train_root
        car.matrix_parent_inverse = train_root.matrix_world.inverted()
        # Roof AC unit
        ac = add_box(f"RoofAC_{car_idx}", (1.70, 12.2 + cy, 3.62), (1.65, 4.8, 0.28), m_steel, bevel=0.04)
        ac.parent = train_root
        ac.matrix_parent_inverse = train_root.matrix_world.inverted()
        # Undercarriage bogie skirt
        bog = add_box(f"Bogie_{car_idx}", (1.70, 12.2 + cy, 0.34), (2.40, 12.8, 0.46), m_steel)
        bog.parent = train_root
        bog.matrix_parent_inverse = train_root.matrix_world.inverted()
        # Glowing interior windows along platform-facing left side (x = 0.29)
        for wi in range(5):
            wy = 12.2 + cy - 5.2 + wi * 2.55
            win = add_box(f"Win_{car_idx}_{wi}", (0.30, wy, 2.22), (0.04, 1.78, 1.02), m_cabin)
            win.parent = train_root
            win.matrix_parent_inverse = train_root.matrix_world.inverted()
            # Dark glossy window frame glass slightly outside
            frm = add_box(f"Frame_{car_idx}_{wi}", (0.27, wy, 2.22), (0.02, 1.88, 1.12), m_glass)
            frm.parent = train_root
            frm.matrix_parent_inverse = train_root.matrix_world.inverted()

    # Front nose windshield & twin blinding headlights on lead car (front face at y = 12.2 - 7.05 = 5.15!)
    ws = add_box("FrontWindshield", (1.70, 5.10, 2.38), (2.28, 0.08, 1.15), m_glass, bevel=0.02)
    ws.parent = train_root; ws.matrix_parent_inverse = train_root.matrix_world.inverted()
    for sx in (-0.84, 0.84):
        hl = add_box(f"Headlight_{sx}", (1.70 + sx, 5.08, 1.32), (0.34, 0.08, 0.22), m_headlight)
        hl.parent = train_root; hl.matrix_parent_inverse = train_root.matrix_world.inverted()
    # Front LED destination strip
    dest = add_box("FrontDest", (1.70, 5.09, 3.16), (1.15, 0.06, 0.24), m_led)
    dest.parent = train_root; dest.matrix_parent_inverse = train_root.matrix_world.inverted()

    # Keyframe speeding motion along -Y (approaching fast at ~95 km/h = 26.4 m/s -> 1.1m per 1/24s frame!)
    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = 5
    sc.frame_set(1)
    train_root.location = (1.70, 12.2 + (2.6 if use_mblur else 0.0), 1.98)
    train_root.keyframe_insert(data_path="location", frame=1)
    sc.frame_set(3)
    train_root.location = (1.70, 12.2, 1.98)
    train_root.keyframe_insert(data_path="location", frame=3)
    sc.frame_set(5)
    train_root.location = (1.70, 12.2 - (2.6 if use_mblur else 0.0), 1.98)
    train_root.keyframe_insert(data_path="location", frame=5)
    for fc in train_root.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    sc.frame_set(3)

    # 6. World Atmosphere & Dramatic Lighting
    world = bpy.data.worlds.new("StationWorld")
    sc.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    if wet_night:
        # Shibuya night energy balance (@Nkondo_funtech): ultra-low deep indigo sky so emissives drive reflections!
        bg.inputs["Color"].default_value = (0.008, 0.014, 0.032, 1.0)
        bg.inputs["Strength"].default_value = 0.45
        wnt.links.new(bg.outputs[0], wout.inputs[0])
    else:
        sky = wnt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_disc = True
        sky.sun_elevation = math.radians(12.5 if use_vol else 26.0)
        sky.sun_rotation = math.radians(-58.0)
        sky.air_density = 1.6
        sky.dust_density = 2.4
        sky.ozone_density = 1.8
        bg.inputs["Strength"].default_value = 0.35 if use_vol else 0.55
        wnt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        wnt.links.new(bg.outputs[0], wout.inputs[0])

    # Local volumetric haze domain for angled sunbeams / night headlight mist (@DemNikoArt)
    if use_vol:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.2, 14.0, 3.0))
        vbox = bpy.context.active_object
        vbox.name = "StationHazeVolume"
        vbox.scale = (14.0, 52.0, 7.0)
        bpy.ops.object.transform_apply(scale=True)
        vmat = bpy.data.materials.new("HazeVol")
        vmat.use_nodes = True
        vnt = vmat.node_tree; vnt.nodes.clear()
        vout = vnt.nodes.new("ShaderNodeOutputMaterial")
        pvol = vnt.nodes.new("ShaderNodeVolumePrincipled")
        pvol.inputs["Color"].default_value = (0.76, 0.84, 0.96, 1.0) if wet_night else (1.0, 0.92, 0.80, 1.0)
        pvol.inputs["Density"].default_value = 0.014 if wet_night else 0.011
        pvol.inputs["Anisotropy"].default_value = 0.68
        vnt.links.new(pvol.outputs[0], vout.inputs[1])
        vbox.data.materials.append(vmat)

    # Practical platform warm-white area fills & headlight spot beam in wet night hero
    if wet_night:
        for py in (2.0, 9.5, 17.5):
            ldata = bpy.data.lights.new(f"TubeLight_{py}", "AREA")
            ldata.energy = 240.0
            ldata.color = (0.85, 0.94, 1.0)
            ldata.shape = "RECTANGLE"; ldata.size = 0.35; ldata.size_y = 2.2
            lobj = bpy.data.objects.new(f"TubeLight_{py}", ldata)
            lobj.location = (-1.45, py, 4.44)
            bpy.context.collection.objects.link(lobj)
        # Headlight twin volumetric spotlights projecting forward along the tracks!
        for sx in (-0.82, 0.82):
            sdata = bpy.data.lights.new(f"TrainBeam_{sx}", "SPOT")
            sdata.energy = 6500.0
            sdata.color = (1.0, 0.93, 0.78)
            sdata.spot_size = math.radians(38.0)
            sdata.spot_blend = 0.55
            sobj = bpy.data.objects.new(f"TrainBeam_{sx}", sdata)
            sobj.location = (1.70 + sx, 4.95, 1.32)
            sobj.rotation_euler = (math.radians(84.0), 0.0, 0.0)
            bpy.context.collection.objects.link(sobj)
        # Warm amber sign spill on wet platform
        adata = bpy.data.lights.new("AmberSpill", "POINT")
        adata.energy = 160.0; adata.color = (1.0, 0.62, 0.22); adata.shadow_soft_size = 0.5
        aobj = bpy.data.objects.new("AmberSpill", adata)
        aobj.location = (-1.55, 10.6, 3.2)
        bpy.context.collection.objects.link(aobj)

    # 7. Dramatic trackside 35mm cinema camera looking down platform toward speeding express train & signage
    cam_data = bpy.data.cameras.new("TracksideCam")
    cam_data.lens = 38.0
    cam_data.dof.use_dof = not sterile
    cam_data.dof.focus_distance = 7.6
    cam_data.dof.aperture_fstop = 4.0
    cam = bpy.data.objects.new("TracksideCam", cam_data)
    cam.location = (-1.28, -1.65, 2.02)
    direction = Vector((0.35, 10.5, 2.35)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam)
    sc.camera = cam

    out_path = OUT_DIR / f"panel_{regime}.png"
    sc.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def add_anamorphic_lens_flare(img: Image.Image) -> Image.Image:
    """Apply physical horizontal anamorphic streak & subtle spectral rainbow flare from bright highlights (@ai_funss)."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    bright = np.clip((luma - 0.82) / 0.18, 0.0, 1.0) ** 2.0

    # Wide horizontal cyan-amber anamorphic streak from train headlights
    streak_src = Image.fromarray((bright * 255.0).clip(0, 255).astype(np.uint8), mode="L")
    # Stretch horizontally by strong 1D-like separable blur
    s1 = streak_src.resize((w // 4, h), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=18))
    s1 = s1.resize((w, h), Image.Resampling.BILINEAR)
    st = np.asarray(s1, dtype=np.float32) / 255.0
    # Tint streak subtle warm-cyan anamorphic coating
    arr[:, :, 0] += st * 0.26
    arr[:, :, 1] += st * 0.40
    arr[:, :, 2] += st * 0.62

    # Subtle diagonal rainbow optical ghost opposite bright headlight cluster
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ys, xs = np.where(bright > 0.35)
    if ys.size > 10:
        cy, cx = float(ys.mean()), float(xs.mean())
        for frac, rad, rgb in [
            (0.35, 34.0, (0.18, 0.06, 0.22)),
            (0.68, 52.0, (0.06, 0.18, 0.16)),
            (1.05, 26.0, (0.20, 0.14, 0.05)),
        ]:
            gx = w - cx * frac - (1.0 - frac) * (w * 0.5)
            gy = h - cy * frac - (1.0 - frac) * (h * 0.5)
            d = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
            ring = np.exp(-((d - rad * 0.72) ** 2) / (2.0 * (rad * 0.24) ** 2)) * 0.35
            arr[:, :, 0] += ring * rgb[0]
            arr[:, :, 1] += ring * rgb[1]
            arr[:, :, 2] += ring * rgb[2]

    return Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def main() -> None:
    t0 = time.time()
    sign_path, led_path = generate_station_signage_textures()
    regimes = ["A_sterile", "B_procedural_sign", "C_motion_vol", "D_night_hero"]
    imgs = {}
    metrics: dict[str, object] = {"study": 41, "panels": {}}

    for r in regimes:
        rt0 = time.time()
        build_station_and_train(r, sign_path, led_path)
        im = Image.open(OUT_DIR / f"panel_{r}.png").convert("RGB")
        if r == "D_night_hero":
            im = add_anamorphic_lens_flare(im)
            im.save(OUT_DIR / f"panel_{r}_flare.png")
        imgs[r] = im
        arr = np.asarray(im, dtype=np.float32) / 255.0
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        grad = float(np.abs(np.diff(luma, axis=1)).mean() + np.abs(np.diff(luma, axis=0)).mean())
        metrics["panels"][r] = {
            "mean_luma": round(float(luma.mean()), 4),
            "p99_luma": round(float(np.percentile(luma, 99)), 4),
            "mean_grad": round(grad, 5),
            "render_sec": round(time.time() - rt0, 2),
        }
        print(f"[Study 41] Rendered {r} in {metrics['panels'][r]['render_sec']}s")

    # Compose 2x2 A/B verification plate
    w, h = imgs["A_sterile"].size
    pad, hdr_h = 12, 54
    plate = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3 + hdr_h), (10, 13, 19))
    draw = ImageDraw.Draw(plate)
    try:
        fh = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        fh = fl = ImageFont.load_default()

    draw.text(
        (pad + 6, 15),
        "Study #41 (Blender 4.2 Cycles OptiX + OIDN) — Procedural Commuter Station, Crisp Signage & Motion Blur",
        fill=(238, 244, 252),
        font=fh,
    )
    items = [
        (imgs["A_sterile"], (pad, hdr_h + pad), "A. Sterile Baseline (Flat Concrete · Blank Sign · Zero Motion Blur)"),
        (imgs["B_procedural_sign"], (pad * 2 + w, hdr_h + pad), "B. Pure Procedural Steel/Concrete Wear + Crisp Bitmap Signage Split"),
        (imgs["C_motion_vol"], (pad, hdr_h + pad * 2 + h), "C. Volumetric Golden Sunbeams + True 3D Shutter Motion Blur (95 km/h)"),
        (imgs["D_night_hero"], (pad * 2 + w, hdr_h + pad * 2 + h), "D. Rainy Night Energy Balance + Emissive Wet Reflections + Anamorphic Flare"),
    ]
    for im, (px, py), lbl in items:
        plate.paste(im, (px, py))
        draw.rectangle([px, py + h - 30, px + w, py + h], fill=(9, 13, 19))
        draw.text((px + 10, py + h - 24), lbl, fill=(238, 245, 252), font=fl)

    plate.save(OUT_DIR / "study41_ab_comparison.png")
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "study41_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Study 41] Complete:", json.dumps(metrics))


if __name__ == "__main__":
    main()
