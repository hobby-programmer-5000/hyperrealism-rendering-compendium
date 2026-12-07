#!/usr/bin/env python3
"""Study #49: Aesthetic Intelligence Benchmark I — Anti-Tech-Demo Restraint vs CG Soup (Blender 4.2 Cycles OptiX).

Controlled art-direction experiment keeping the exact same hero geometry (weathered antique brass sextant,
folded nautical chart, leather logbook, oak desk, gothic stone window) and camera while varying ONLY
aesthetic judgment & effect restraint:
  - A. v1.0 Tech-Demo Overload ("CG Soup"): 3-point neon cyan/magenta fill, indoor desk puddle, uniform wall noise, fake fog cone
  - B. Sterile Physics-Only PBR: valid IOR/roughness under flat neutral lighting (zero value hierarchy, emotionally dead)
  - C. v2.0 Stage 0 Art-Directed: 1 motivated dusk window + 1 warm 2050K practical brass lamp + 70% dark rest + Gurney Gamut Mask
  - D. v2.0 Critique-Verified Master + embedded 64x36 Grayscale Squint Test & live Aesthetic Scoreboard (A vs B vs C)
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
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(os.environ.get("STUDY49_OUT", "/workspace/outputs/study49"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(samples: int = 192, w: int = 960, h: int = 540, exposure: float = 0.0) -> None:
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
    sc.cycles.volume_bounces = 2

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
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Punchy"
    except Exception:
        sc.view_settings.look = "None"
    sc.view_settings.exposure = exposure


def make_desk_mat(tech_demo_puddle: bool, noisy: bool) -> bpy.types.Material:
    mat = bpy.data.materials.new("OakDesk")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.6, 8.5, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 9.0 if noisy else 2.6
    n.inputs["Detail"].default_value = 12.0 if noisy else 6.0
    n.inputs["Roughness"].default_value = 0.72
    nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])

    mc = nt.nodes.new("ShaderNodeMix")
    mc.data_type = "RGBA"
    nt.links.new(n.outputs["Fac"], mc.inputs[0])
    mc.inputs[6].default_value = (0.045, 0.026, 0.014, 1.0)
    mc.inputs[7].default_value = (0.14, 0.082, 0.042, 1.0)
    nt.links.new(mc.outputs[2], bsdf.inputs["Base Color"])

    if tech_demo_puddle:
        # Classic Tech-Demo sin: unmotivated mirror puddle on an indoor oak study desk!
        npud = nt.nodes.new("ShaderNodeTexNoise")
        npud.inputs["Scale"].default_value = 2.2
        npud.inputs["Detail"].default_value = 6.0
        nt.links.new(tc.outputs["Object"], npud.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.42
        mr.inputs["From Max"].default_value = 0.52
        mr.inputs["To Min"].default_value = 0.02
        mr.inputs["To Max"].default_value = 0.65
        mr.clamp = True
        nt.links.new(npud.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
        bsdf.inputs["Coat Weight"].default_value = 0.85
    else:
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.25
        mr.inputs["From Max"].default_value = 0.75
        mr.inputs["To Min"].default_value = 0.38
        mr.inputs["To Max"].default_value = 0.68
        mr.clamp = True
        nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.68 if noisy else 0.14
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_stone_wall_mat(noisy: bool) -> bpy.types.Material:
    mat = bpy.data.materials.new("StoneWall")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 14.0 if noisy else 2.2
    n.inputs["Detail"].default_value = 14.0 if noisy else 4.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])

    mc = nt.nodes.new("ShaderNodeMix")
    mc.data_type = "RGBA"
    nt.links.new(n.outputs["Fac"], mc.inputs[0])
    if noisy:
        # High-contrast uniform noise across 100% of background wall destroys 70% Areas of Rest!
        mc.inputs[6].default_value = (0.04, 0.05, 0.06, 1.0)
        mc.inputs[7].default_value = (0.38, 0.40, 0.42, 1.0)
    else:
        # Quiet muted dark-slate stone letting shadows dissolve into Lost Edges!
        mc.inputs[6].default_value = (0.032, 0.038, 0.048, 1.0)
        mc.inputs[7].default_value = (0.088, 0.095, 0.108, 1.0)
    nt.links.new(mc.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.88

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.85 if noisy else 0.12
    bump.inputs["Distance"].default_value = 0.025
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_antique_brass_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("AntiqueBrass")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 18.0
    n.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])

    mc = nt.nodes.new("ShaderNodeMix")
    mc.data_type = "RGBA"
    nt.links.new(n.outputs["Fac"], mc.inputs[0])
    mc.inputs[6].default_value = (0.48, 0.31, 0.10, 1.0)
    mc.inputs[7].default_value = (0.88, 0.68, 0.28, 1.0)
    nt.links.new(mc.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.94

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.25
    mr.inputs["From Max"].default_value = 0.78
    mr.inputs["To Min"].default_value = 0.14
    mr.inputs["To Max"].default_value = 0.42
    mr.clamp = True
    nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    return mat


def make_parchment_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("NauticalChart")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 9.0
    n.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mc = nt.nodes.new("ShaderNodeMix")
    mc.data_type = "RGBA"
    nt.links.new(n.outputs["Fac"], mc.inputs[0])
    mc.inputs[6].default_value = (0.34, 0.27, 0.18, 1.0)
    mc.inputs[7].default_value = (0.56, 0.47, 0.34, 1.0)
    nt.links.new(mc.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.86
    return mat


def make_leather_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("DarkLeather")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.055, 0.025, 0.018, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.54
    return mat


def add_bevel(ob: bpy.types.Object, width: float = 0.004) -> None:
    mod = ob.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = 2


def build_sextant_hero(m_brass: bpy.types.Material) -> None:
    """Build an unmistakable sculpted antique brass astronomical sextant + compass rose centerpiece."""
    cx, cy, cz = 0.02, -0.02, 0.015
    # 1. Graduated 110-degree curved brass arc + twin spokes + central index pivot
    bm = bmesh.new()
    segs = 28
    r_in, r_out, h_arc = 0.22, 0.265, 0.024
    ang0, ang1 = math.radians(-52.0), math.radians(52.0)
    ring_verts = []
    for i in range(segs + 1):
        a = ang0 + (ang1 - ang0) * (i / segs)
        ca, sa = math.cos(a), math.sin(a)
        v0 = bm.verts.new((cx + r_in * sa, cy + r_in * ca - 0.14, cz))
        v1 = bm.verts.new((cx + r_out * sa, cy + r_out * ca - 0.14, cz))
        v2 = bm.verts.new((cx + r_out * sa, cy + r_out * ca - 0.14, cz + h_arc))
        v3 = bm.verts.new((cx + r_in * sa, cy + r_in * ca - 0.14, cz + h_arc))
        ring_verts.append((v0, v1, v2, v3))
    for i in range(segs):
        a0, a1, a2, a3 = ring_verts[i]
        b0, b1, b2, b3 = ring_verts[i + 1]
        bm.faces.new((a0, b0, b1, a1))
        bm.faces.new((a3, a2, b2, b3))
        bm.faces.new((a1, b1, b2, a2))
        bm.faces.new((a0, a3, b3, b0))
    bm.faces.new(ring_verts[0])
    bm.faces.new(tuple(reversed(ring_verts[-1])))

    me = bpy.data.meshes.new("SextantArc")
    bm.to_mesh(me)
    bm.free()
    ob_arc = bpy.data.objects.new("SextantArc", me)
    ob_arc.data.materials.append(m_brass)
    bpy.context.collection.objects.link(ob_arc)
    add_bevel(ob_arc, 0.0025)

    # 2. Twin structural radial struts + sweeping index arm + vernier clamp + central hub drum
    piv = Vector((cx, cy - 0.14, cz + 0.014))
    for deg, rad_len, thick in [(-46.0, 0.245, 0.014), (46.0, 0.245, 0.014), (0.0, 0.245, 0.011), (18.0, 0.275, 0.016)]:
        a = math.radians(deg)
        end = piv + Vector((math.sin(a) * rad_len, math.cos(a) * rad_len, 0.0))
        mid = (piv + end) * 0.5
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=mid)
        st = bpy.context.active_object
        st.scale = (thick, rad_len, 0.020)
        st.rotation_euler = (0.0, 0.0, -a)
        bpy.ops.object.transform_apply(scale=True)
        st.data.materials.append(m_brass)
        add_bevel(st, 0.002)

    # Central brass pivot drum & index mirror housing (tall silhouette catches warm lamp key!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.052, depth=0.068, location=(piv.x, piv.y, cz + 0.036))
    hub = bpy.context.active_object
    hub.data.materials.append(m_brass)
    add_bevel(hub, 0.003)

    # Brass sighting telescope barrel resting across the frame
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.026, depth=0.25, location=(cx + 0.095, cy - 0.02, cz + 0.072))
    tel = bpy.context.active_object
    tel.rotation_euler = (math.radians(82.0), 0.0, math.radians(-24.0))
    tel.data.materials.append(m_brass)
    add_bevel(tel, 0.002)

    # Telescope mounting pedestal + horizon mirror frame
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.014, depth=0.064, location=(cx + 0.085, cy - 0.02, cz + 0.036))
    ped = bpy.context.active_object
    ped.data.materials.append(m_brass)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx - 0.065, cy - 0.03, cz + 0.065))
    mir = bpy.context.active_object
    mir.scale = (0.012, 0.058, 0.072)
    mir.rotation_euler = (0.0, 0.0, math.radians(22.0))
    bpy.ops.object.transform_apply(scale=True)
    mir.data.materials.append(m_brass)
    add_bevel(mir, 0.002)

    # Companion pocket brass compass beside sextant
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.056, depth=0.026, location=(cx - 0.25, cy - 0.08, cz + 0.013))
    comp = bpy.context.active_object
    comp.data.materials.append(m_brass)
    add_bevel(comp, 0.0025)


def build_study_room(regime: str) -> None:
    clear_scene()
    is_tech_demo = (regime == "A_techdemo")
    is_flat_pbr = (regime == "B_flat_pbr")
    is_art = regime in ("C_art_directed", "D_critique_hero")

    configure_cycles(samples=176 if is_flat_pbr else 224, w=960, h=540, exposure=0.25 if is_art else 0.05)

    m_desk = make_desk_mat(tech_demo_puddle=is_tech_demo, noisy=is_tech_demo)
    m_wall = make_stone_wall_mat(noisy=is_tech_demo)
    m_brass = make_antique_brass_mat()
    m_chart = make_parchment_mat()
    m_leather = make_leather_mat()

    # Oak desk top (y in [-0.7..0.7], z=0)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.04))
    desk = bpy.context.active_object
    desk.scale = (2.8, 1.5, 0.08)
    bpy.ops.object.transform_apply(scale=True)
    desk.data.materials.append(m_desk)
    add_bevel(desk, 0.006)

    # Quiet stone back wall (y=0.72) + left wall (x=-1.35) framing a dusk gothic window recess!
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.35, 0.78, 0.85))
    bwall = bpy.context.active_object
    bwall.scale = (2.4, 0.16, 2.2)
    bpy.ops.object.transform_apply(scale=True)
    bwall.data.materials.append(m_wall)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.45, 0.78, 0.85))
    lwall = bpy.context.active_object
    lwall.scale = (0.75, 0.16, 2.2)
    bpy.ops.object.transform_apply(scale=True)
    lwall.data.materials.append(m_wall)

    # Window mullion crossbars in the recessed opening x in [-1.08..-0.85]
    for mx, mz, sx, sz in [(-0.96, 0.55, 0.035, 1.4), (-0.96, 0.45, 0.45, 0.035), (-0.96, 0.85, 0.45, 0.035)]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(mx, 0.76, mz))
        mul = bpy.context.active_object
        mul.scale = (sx, 0.05, sz)
        bpy.ops.object.transform_apply(scale=True)
        mul.data.materials.append(m_wall)

    # Subtle nautical parchment sheet resting gently beneath the brass sextant
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.04, 0.02, 0.004))
    ch = bpy.context.active_object
    ch.scale = (0.64, 0.46, 1.0)
    ch.rotation_euler = (0.0, 0.0, math.radians(-8.0))
    bpy.ops.object.transform_apply(scale=True)
    ch.data.materials.append(m_chart)

    # Two dark leather-bound books anchoring the right-rear secondary mass (20% Medium shape, low contrast!)
    for idx, (bx, by, bz, rotz) in enumerate([(0.58, 0.16, 0.032, 0.18), (0.56, 0.19, 0.090, -0.08)]):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(bx, by, bz))
        bk = bpy.context.active_object
        bk.scale = (0.34, 0.24, 0.058)
        bk.rotation_euler = (0.0, 0.0, rotz)
        bpy.ops.object.transform_apply(scale=True)
        bk.data.materials.append(m_leather)
        add_bevel(bk, 0.004)

    # Hero Antique Brass Sextant + Pocket Compass
    build_sextant_hero(m_brass)

    # Practical Brass Hooded Desk Lamp silhouette on upper-left (motivates warm key in C/D!)
    if is_art:
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.065, depth=0.02, location=(-0.54, 0.18, 0.01))
        bpy.context.active_object.data.materials.append(m_brass)
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.011, depth=0.38, location=(-0.54, 0.18, 0.20))
        bpy.context.active_object.data.materials.append(m_brass)
        bpy.ops.mesh.primitive_cone_add(vertices=28, radius1=0.095, radius2=0.032, depth=0.11, end_fill_type="NOTHING", location=(-0.44, 0.12, 0.39))
        shade = bpy.context.active_object
        shade.rotation_euler = (math.radians(-18.0), math.radians(32.0), math.radians(-15.0))
        shade.data.materials.append(m_brass)

    # World & Lighting per Regime!
    world = bpy.data.worlds.new("StudyWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    bg = wnt.nodes["Background"]

    if is_tech_demo:
        # Mode A (v1.0 Tech-Demo Overload): Neon cyan/magenta 3-point fills + fake indoor fog cone + harsh ambient!
        bg.inputs["Color"].default_value = (0.14, 0.18, 0.24, 1.0)
        bg.inputs["Strength"].default_value = 0.65
        lights = [
            ("NeonCyan", "AREA", (-0.9, -0.7, 0.8), (0.0, 0.0, 0.05), 110.0, (0.08, 0.85, 1.0), 0.7),
            ("NeonMagenta", "AREA", (0.95, -0.5, 0.75), (0.0, 0.0, 0.05), 95.0, (1.0, 0.12, 0.68), 0.7),
            ("PlasticRim", "SPOT", (0.0, 0.62, 0.9), (0.0, 0.0, 0.05), 160.0, (1.0, 0.65, 0.15), 0.25),
            ("FlatFill", "AREA", (0.0, -1.2, 0.55), (0.0, 0.2, 0.15), 75.0, (0.88, 0.92, 1.0), 1.4),
        ]
        for lname, ltype, loc, tgt, energy, col, sz in lights:
            ld = bpy.data.lights.new(lname, type=ltype)
            ld.energy = energy
            ld.color = col
            if ltype == "AREA":
                ld.size = sz
            lo = bpy.data.objects.new(lname, ld)
            lo.location = Vector(loc)
            lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)
        # Unmotivated indoor fog box washing out black levels!
        bpy.ops.mesh.primitive_cube_add(size=4.0, location=(0.0, 0.0, 0.8))
        fv = bpy.context.active_object
        fm = bpy.data.materials.new("FakeFog")
        fm.use_nodes = True
        fnt = fm.node_tree
        fnt.nodes.clear()
        fout = fnt.nodes.new("ShaderNodeOutputMaterial")
        fpv = fnt.nodes.new("ShaderNodeVolumePrincipled")
        fpv.inputs["Density"].default_value = 0.085
        fpv.inputs["Color"].default_value = (0.72, 0.80, 0.96, 1.0)
        fnt.links.new(fpv.outputs[0], fout.inputs[1])
        fv.data.materials.append(fm)

    elif is_flat_pbr:
        # Mode B (Physics-Only Sterile PBR): uniform neutral studio ambient — valid BRDF, zero value hierarchy!
        bg.inputs["Color"].default_value = (0.52, 0.54, 0.56, 1.0)
        bg.inputs["Strength"].default_value = 1.05
        ld = bpy.data.lights.new("OverheadFlat", type="AREA")
        ld.energy = 110.0
        ld.size = 2.8
        lo = bpy.data.objects.new("OverheadFlat", ld)
        lo.location = Vector((0.0, -0.3, 1.8))
        bpy.context.collection.objects.link(lo)

    else:
        # Modes C & D (v2.0 Stage 0 Art-Directed): Deakins single motivated dusk window + 1 warm 2100K practical desk lamp!
        # Lamp placed cleanly below open shade rim so warm key illuminates the brass sextant while 70% stone/oak stays quiet!
        bg.inputs["Color"].default_value = (0.012, 0.022, 0.048, 1.0)
        bg.inputs["Strength"].default_value = 0.55

        # Motivated Light 1: Cool slate dusk sky pouring through the recessed gothic window on the left!
        ld_win = bpy.data.lights.new("DuskWindowKey", type="AREA")
        ld_win.energy = 95.0
        ld_win.color = (0.34, 0.58, 0.98)
        ld_win.shape = "RECTANGLE"
        ld_win.size = 0.45
        ld_win.size_y = 0.95
        lo_win = bpy.data.objects.new("DuskWindowKey", ld_win)
        lo_win.location = Vector((-1.05, 0.42, 0.58))
        lo_win.rotation_euler = (Vector((0.06, -0.02, 0.04)) - lo_win.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo_win)

        # Motivated Light 2: Unoccluded warm 2100K practical desk lamp cone grazing the antique brass sextant & parchment!
        ld_lamp = bpy.data.lights.new("PracticalDeskLamp", type="SPOT")
        ld_lamp.energy = 115.0 if regime == "D_critique_hero" else 88.0
        ld_lamp.color = (1.0, 0.58, 0.24)
        ld_lamp.spot_size = math.radians(66.0)
        ld_lamp.spot_blend = 0.58
        ld_lamp.shadow_soft_size = 0.055
        lo_lamp = bpy.data.objects.new("PracticalDeskLamp", ld_lamp)
        lo_lamp.location = Vector((-0.34, 0.06, 0.30))
        lo_lamp.rotation_euler = (Vector((0.04, -0.04, 0.03)) - lo_lamp.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo_lamp)

    # Identical 50mm intimate narrative framing across all 4 regimes!
    cam_d = bpy.data.cameras.new("StudyCam")
    cam_d.lens = 50.0
    if is_art:
        cam_d.dof.use_dof = True
        cam_d.dof.focus_distance = 1.04
        cam_d.dof.aperture_fstop = 4.0  # Gentle natural depth separation, NOT extreme tilt-shift blur!
    cam_o = bpy.data.objects.new("StudyCam", cam_d)
    cam_o.location = Vector((-0.08, -0.96, 0.42))
    cam_o.rotation_euler = (Vector((0.04, 0.02, 0.06)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o

    bpy.context.scene.render.filepath = str(OUT_DIR / f"panel_{regime}.png")
    bpy.ops.render.render(write_still=True)


def evaluate_perceptual_critique(img_path: Path) -> dict:
    """Invoke the exact calibrated v2.1 `hyperrealism_cli.py critique` CLI (single source of truth)."""
    import subprocess
    import sys

    cli = Path("/workspace/hyperrealism_cli.py")
    out_j = OUT_DIR / f"critique_{img_path.stem}.json"
    subprocess.run(
        [sys.executable, str(cli), "critique", "--image", str(img_path), "--intent", "moody", "--output", str(out_j)],
        check=True,
    )
    d = json.loads(out_j.read_text(encoding="utf-8"))
    return {
        "score": int(d["aesthetic_score"]),
        "verdict": d["verdict"],
        "mean_luma": d["pillars"]["squint_value_structure"]["metrics"]["mean_luma"],
        "value_range": d["pillars"]["squint_value_structure"]["metrics"]["value_range"],
        "specular_headroom": d["pillars"]["squint_value_structure"]["metrics"]["specular_headroom"],
        "rest_area_ratio": d["pillars"]["visual_rest_70_30"]["metrics"]["rest_area_ratio"],
        "top20_energy_share": d["pillars"]["focal_salience_focus"]["metrics"]["top20_energy_share"],
        "high_sat_pct": d["pillars"]["gamut_and_agx_restraint"]["metrics"]["high_sat_pct"],
        "neon_clip_pct": d["pillars"]["gamut_and_agx_restraint"]["metrics"]["notorious_six_clip_pct"],
        "border_to_interior": d["pillars"]["interior_vs_edge_discipline"]["metrics"]["border_to_interior_ratio"],
        "recommendations": d["recommendations"],
    }


def main() -> None:
    t0 = time.time()
    regimes = ["A_techdemo", "B_flat_pbr", "C_art_directed", "D_critique_hero"]
    imgs = {}
    metrics: dict[str, object] = {"study": 49, "panels": {}}

    for r in regimes:
        rt0 = time.time()
        build_study_room(r)
        p_img = OUT_DIR / f"panel_{r}.png"
        im = Image.open(p_img).convert("RGB")
        crit = evaluate_perceptual_critique(p_img)
        crit["render_sec"] = round(time.time() - rt0, 2)
        metrics["panels"][r] = crit
        imgs[r] = im
        print(f"[Study 49] {r}: score={crit['score']}/100 ({crit['verdict']}) val={crit['value_range']:.2f} rest={crit['rest_area_ratio']:.2f} foc={crit['top20_energy_share']:.2f} sat65={crit['high_sat_pct']*100:.1f}% ({crit['render_sec']}s)")

    # Embed a crisp 64x36 Grayscale Squint Test proof + live A/B/C/D score card on Panel D!
    hd = imgs["D_critique_hero"].copy()
    w, h = hd.size
    sq = imgs["D_critique_hero"].resize((64, 36), Image.Resampling.BILINEAR).convert("L").convert("RGB")
    sw, sh = int(w * 0.24), int(h * 0.24)
    sq_big = sq.resize((sw, sh), Image.Resampling.NEAREST)
    sx, sy = w - sw - 16, 16
    hd.paste(sq_big, (sx, sy))
    dd = ImageDraw.Draw(hd)
    dd.rectangle([sx - 2, sy - 2, sx + sw + 1, sy + sh + 1], outline=(110, 235, 255), width=2)
    try:
        fh = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except Exception:
        fh = fl = fs = ImageFont.load_default()
    dd.rectangle([sx, sy + sh - 19, sx + sw, sy + sh], fill=(8, 14, 22))
    dd.text((sx + 6, sy + sh - 16), "64x36 SQUINT VALUE PROOF", fill=(110, 245, 255), font=fs)
    imgs["D_critique_hero"] = hd

    pad, hdr_h = 12, 54
    plate = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3 + hdr_h), (10, 13, 19))
    draw = ImageDraw.Draw(plate)
    sa = metrics["panels"]["A_techdemo"]["score"]
    sb = metrics["panels"]["B_flat_pbr"]["score"]
    sc = metrics["panels"]["C_art_directed"]["score"]
    sd = metrics["panels"]["D_critique_hero"]["score"]

    draw.text(
        (pad + 6, 15),
        f"Study #49 (OptiX · Aesthetic Intelligence Test I) — Restraint & Motivated Light vs Tech-Demo CG Soup (A:{sa} B:{sb} C:{sc} D:{sd})",
        fill=(238, 244, 252),
        font=fh,
    )
    items = [
        (imgs["A_techdemo"], (pad, hdr_h + pad), f"A. v1.0 Tech-Demo Overload: Neon Fills + Desk Puddle + Wall Noise + Fake Fog ({sa}/100)"),
        (imgs["B_flat_pbr"], (pad * 2 + w, hdr_h + pad), f"B. Sterile Physics-Only PBR: Valid IOR, Flat Value Hierarchy ({sb}/100)"),
        (imgs["C_art_directed"], (pad, hdr_h + pad * 2 + h), f"C. v2.0 Stage 0 Art-Directed: Motivated Window + 2050K Lamp + 70% Rest ({sc}/100)"),
        (imgs["D_critique_hero"], (pad * 2 + w, hdr_h + pad * 2 + h), f"D. v2.0 Critique-Verified Master + 64x36 Squint Value Proof ({sd}/100)"),
    ]
    for im, (px, py), lbl in items:
        plate.paste(im, (px, py))
        draw.rectangle([px, py + h - 30, px + w, py + h], fill=(9, 13, 19))
        draw.text((px + 10, py + h - 24), lbl, fill=(238, 245, 252), font=fl)

    plate.save(OUT_DIR / "study49_ab_comparison.png")
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "study49_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Study 49] Complete:", json.dumps(metrics))


if __name__ == "__main__":
    main()
