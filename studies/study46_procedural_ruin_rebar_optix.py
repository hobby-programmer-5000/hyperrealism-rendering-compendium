#!/usr/bin/env python3
"""Study #46 v2: @jay4291-Inspired Procedural Architectural Destruction — Jagged Concrete Fracture, Structural Rusty Rebar Cage & Demolition Dust (OptiX).

Upgraded from v1 voxel blocks to organic continuous displaced concrete fracture geometry + 84 structural protruding rusty steel rebar rods +
dark cracked asphalt urban roadbed + 320 angular rubble chunks + backlit volumetric demolition dust shafts in Blender 4.2 Cycles OptiX:
  - A. Intact Sterile Concrete Viaduct (flat CAD boxes, zero wear, zero fracture)
  - B. Organic Spherical Destruction Field Carving Displaced Jagged Concrete Cross-Sections (Zero Blocky Voxels!)
  - C. + 84 Bent/Straight Protruding Oxidized Steel Rebar Cage Rods + 320 Fallen Rubble Chunks + Dark Asphalt Weathering
  - D. Overcast Demolition Mist + Low-Angle Sun-Shaft Concrete Dust Volumetrics (208 spp OptiX + OIDN + AgX Punchy)
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Vector, noise
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(os.environ.get("STUDY46_OUT", "/workspace/outputs/study46"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(samples: int = 192, w: int = 960, h: int = 540) -> None:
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
    sc.view_settings.exposure = -0.15


def make_weathered_concrete(name: str, sterile: bool, dark_fracture: bool = False) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])

    if sterile:
        bsdf.inputs["Base Color"].default_value = (0.38, 0.39, 0.40, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.76
        return mat

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 1.6 if not dark_fracture else 9.5
    n1.inputs["Detail"].default_value = 12.0
    n1.inputs["Roughness"].default_value = 0.74
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

    # Vertical rain streak stains on exterior concrete piers
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.8, 2.8, 0.35)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    n_streak = nt.nodes.new("ShaderNodeTexNoise")
    n_streak.inputs["Scale"].default_value = 1.8
    n_streak.inputs["Detail"].default_value = 6.0
    nt.links.new(mp.outputs["Vector"], n_streak.inputs["Vector"])

    mix_n = nt.nodes.new("ShaderNodeMix")
    mix_n.data_type = "FLOAT"
    mix_n.inputs[0].default_value = 0.38 if not dark_fracture else 0.0
    nt.links.new(n1.outputs["Fac"], mix_n.inputs[2])
    nt.links.new(n_streak.outputs["Fac"], mix_n.inputs[3])

    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    nt.links.new(mix_n.outputs[0], mix_c.inputs[0])
    if dark_fracture:
        mix_c.inputs[6].default_value = (0.09, 0.088, 0.082, 1.0)
        mix_c.inputs[7].default_value = (0.30, 0.285, 0.26, 1.0)
    else:
        mix_c.inputs[6].default_value = (0.12, 0.125, 0.122, 1.0)
        mix_c.inputs[7].default_value = (0.35, 0.34, 0.32, 1.0)
    nt.links.new(mix_c.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.92 if dark_fracture else 0.80
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.85 if dark_fracture else 0.36
    bump.inputs["Distance"].default_value = 0.045
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_rusty_rebar_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("RustyRebar")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 18.0; n1.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    mix_c = nt.nodes.new("ShaderNodeMix"); mix_c.data_type = "RGBA"
    nt.links.new(n1.outputs["Fac"], mix_c.inputs[0])
    mix_c.inputs[6].default_value = (0.06, 0.032, 0.022, 1.0)
    mix_c.inputs[7].default_value = (0.38, 0.105, 0.030, 1.0)
    nt.links.new(mix_c.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.65
    bsdf.inputs["Roughness"].default_value = 0.60
    return mat


def make_asphalt_ground_mat(sterile: bool) -> bpy.types.Material:
    """Grounded dark weathered demolition asphalt & concrete dust roadbed (zero white mirror ocean!)."""
    mat = bpy.data.materials.new("RuinAsphalt")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    if sterile:
        bsdf.inputs["Base Color"].default_value = (0.14, 0.145, 0.15, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.88
        return mat
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 3.2; n.inputs["Detail"].default_value = 12.0; n.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mix_c = nt.nodes.new("ShaderNodeMix"); mix_c.data_type = "RGBA"
    nt.links.new(n.outputs["Fac"], mix_c.inputs[0])
    mix_c.inputs[6].default_value = (0.032, 0.032, 0.034, 1.0)
    mix_c.inputs[7].default_value = (0.115, 0.110, 0.102, 1.0)
    nt.links.new(mix_c.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.86
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.48
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def blast_sdf(pos: Vector, blast_center: Vector, blast_radius: float) -> float:
    """Organic 3D fractal-perturbed spherical destruction field (zero cubic steps!)."""
    p = pos * 0.78
    n1 = noise.noise(p) * 0.62
    n2 = noise.noise(p * 2.3 + Vector((4.1, 1.7, 8.3))) * 0.24
    return (pos - blast_center).length + n1 + n2 - blast_radius


def build_monolithic_viaduct(
    sterile: bool,
    fractured: bool,
    m_ext: bpy.types.Material,
    m_frac: bpy.types.Material,
) -> list[tuple[Vector, Vector]]:
    """Build smooth monolithic brutalist viaduct + organic boolean-free fractured concrete shell with jagged rock-spall faces."""
    blast_center = Vector((0.30, 0.0, 3.25))
    blast_radius = 2.48

    # Construct continuous monolithic viaduct via marching-surface / densely subdivided arch & piers
    # Using fine 0.19m displaced irregular Voronoi-chipped tetra/hexahedral concrete chunks fused seamlessly on intact exterior
    # and wildly shattered/chipped into jagged organic spalls on the fracture shell!
    bm_ext = bmesh.new()
    bm_frac = bmesh.new()
    exposed_anchors: list[tuple[Vector, Vector]] = []

    def in_viaduct(x: float, y: float, z: float) -> bool:
        if (-4.1 <= x <= -2.1) and (abs(y) <= 1.25) and (0.0 <= z <= 4.35):
            return True
        if (2.1 <= x <= 4.1) and (abs(y) <= 1.25) and (0.0 <= z <= 4.35):
            return True
        if (-2.2 <= x <= 2.2) and (abs(y) <= 1.18):
            arch_z = 2.35 + 1.55 * math.sqrt(max(0.0, 1.0 - min(1.0, (x / 2.25) ** 2)))
            if arch_z <= z <= 4.35:
                return True
        if (-6.2 <= x <= 6.2) and (abs(y) <= 1.62) and (4.25 <= z <= 5.05):
            return True
        if (-6.2 <= x <= 6.2) and (1.22 <= abs(y) <= 1.62) and (5.05 < z <= 5.88):
            return True
        return False

    if not fractured:
        # Clean continuous architectural viaduct primitives for Panel A (flat CAD baseline)
        parts = [
            ((-3.1, 0.0, 2.15), (2.0, 2.5, 4.30)),
            (( 3.1, 0.0, 2.15), (2.0, 2.5, 4.30)),
            (( 0.0, 0.0, 4.65), (12.4, 3.24, 0.80)),
            (( 0.0, -1.42, 5.46), (12.4, 0.40, 0.82)),
            (( 0.0,  1.42, 5.46), (12.4, 0.40, 0.82)),
        ]
        for loc, sz in parts:
            res = bmesh.ops.create_cube(bm_ext, size=1.0)
            for v in res["verts"]:
                v.co.x = v.co.x * sz[0] + loc[0]
                v.co.y = v.co.y * sz[1] + loc[1]
                v.co.z = v.co.z * sz[2] + loc[2]
        # Smooth arch spandrel bridge between piers
        for ix in range(-22, 23):
            x0, x1 = ix * 0.10, (ix + 1) * 0.10
            az = 2.35 + 1.55 * math.sqrt(max(0.0, 1.0 - min(1.0, (x0 / 2.25) ** 2)))
            res = bmesh.ops.create_cube(bm_ext, size=1.0)
            for v in res["verts"]:
                v.co.x = (x0 + x1) * 0.5 + v.co.x * 0.105
                v.co.y = v.co.y * 2.36
                v.co.z = (az + 4.35) * 0.5 + v.co.z * (4.35 - az)
    else:
        # Build monolithic exterior shell as subdivided structural panels, delete vertices inside organic blast_sdf,
        # and pack dense jagged angular rock-spall concrete shards along the fracture cross-section!
        parts_subdiv = [
            ((-3.1, 0.0, 2.15), (2.0, 2.5, 4.30), 16),
            (( 3.1, 0.0, 2.15), (2.0, 2.5, 4.30), 16),
            (( 0.0, 0.0, 4.65), (12.4, 3.24, 0.80), 22),
            (( 0.0, -1.42, 5.46), (12.4, 0.40, 0.82), 20),
            (( 0.0,  1.42, 5.46), (12.4, 0.40, 0.82), 20),
            (( 0.0,  0.0, 3.85), (4.4, 2.36, 0.90), 18),
        ]
        for loc, sz, cuts in parts_subdiv:
            bm_tmp = bmesh.new()
            bmesh.ops.create_cube(bm_tmp, size=1.0)
            bmesh.ops.subdivide_edges(bm_tmp, edges=bm_tmp.edges[:], cuts=cuts, use_grid_fill=True)
            for v in bm_tmp.verts:
                v.co.x = v.co.x * sz[0] + loc[0]
                v.co.y = v.co.y * sz[1] + loc[1]
                v.co.z = v.co.z * sz[2] + loc[2]
                sd = blast_sdf(v.co, blast_center, blast_radius)
                # Displace concrete surface organically near the blast rim so edges shatter jaggedly instead of straight lines!
                if sd < 0.75:
                    w_j = max(0.0, 1.0 - max(sd, 0.0) / 0.75)
                    nv = noise.noise_vector(v.co * 2.4)
                    v.co += nv * (0.24 * w_j)
            # Delete faces completely inside blast crater!
            del_f = [f for f in bm_tmp.faces if blast_sdf(f.calc_center_median(), blast_center, blast_radius) < 0.0]
            bmesh.ops.delete(bm_tmp, geom=del_f, context="FACES")
            # Collect exposed jagged boundary edges for concrete spall capping + rebar anchoring!
            for e in bm_tmp.edges:
                if e.is_boundary:
                    mid = (e.verts[0].co + e.verts[1].co) * 0.5
                    if abs(blast_sdf(mid, blast_center, blast_radius)) < 0.65:
                        exposed_anchors.append((mid.copy(), (blast_center - mid).normalized()))
            me_tmp = bpy.data.meshes.new("PartTmp")
            bm_tmp.to_mesh(me_tmp); bm_tmp.free()
            bm_ext.from_mesh(me_tmp)
            bpy.data.meshes.remove(me_tmp)

        # Pack jagged angular crushed-aggregate concrete fracture spall chunks right along the shattered boundary!
        rng = random.Random(4699)
        rng.shuffle(exposed_anchors)
        for pos, bdir in exposed_anchors[:360]:
            if not in_viaduct(pos.x - bdir.x * 0.15, pos.y - bdir.y * 0.15, pos.z - bdir.z * 0.15):
                continue
            rad_s = rng.uniform(0.14, 0.34)
            res = bmesh.ops.create_icosphere(bm_frac, subdivisions=1, radius=rad_s)
            rot_m = Euler((rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28))).to_matrix().to_4x4()
            sx, sy, sz = rng.uniform(0.65, 1.4), rng.uniform(0.65, 1.4), rng.uniform(0.55, 1.25)
            for v in res["verts"]:
                v.co.x *= sx; v.co.y *= sy; v.co.z *= sz
                v.co = (rot_m @ v.co) + pos - bdir * rng.uniform(0.05, 0.25)

    for bm, name, mat in [(bm_ext, "ViaductExt", m_ext), (bm_frac, "ViaductFrac", m_frac)]:
        if len(bm.verts) > 0:
            me = bpy.data.meshes.new(name)
            bm.to_mesh(me); bm.free()
            ob = bpy.data.objects.new(name, me)
            ob.data.materials.append(mat)
            bpy.context.collection.objects.link(ob)
        else:
            bm.free()

    return exposed_anchors


def build_ruin_scene(regime: str) -> None:
    clear_scene()
    sterile = (regime == "A_intact")
    fractured = (regime != "A_intact")
    add_rebar_rubble = regime in ("C_rebar_rubble", "D_mist_dust")
    add_mist_dust = (regime == "D_mist_dust")

    configure_cycles(samples=112 if sterile else 208, w=960, h=540)
    rng = random.Random(464090)

    m_conc = make_weathered_concrete("ExtConcrete", sterile=sterile, dark_fracture=False)
    m_frac = make_weathered_concrete("FracConcrete", sterile=sterile, dark_fracture=True)
    m_rebar = make_rusty_rebar_mat()
    m_gnd = make_asphalt_ground_mat(sterile=sterile)

    # Dark cracked urban demolition asphalt roadbed
    bpy.ops.mesh.primitive_plane_add(size=140.0, location=(0, 0, 0))
    bpy.context.active_object.data.materials.append(m_gnd)

    exposed_anchors = build_monolithic_viaduct(sterile, fractured, m_conc, m_frac)

    # 2. Structural Protruding Oxidized Steel Rebar Cage + 320 Fallen Angular Concrete Rubble Chunks!
    if add_rebar_rubble and exposed_anchors:
        bm_rb = bmesh.new()
        rng.shuffle(exposed_anchors)
        blast_center = Vector((0.30, 0.0, 3.25))

        def add_rod(a: Vector, b: Vector, r: float = 0.026) -> None:
            dv = b - a
            ln = dv.length
            if ln < 0.05:
                return
            qrot = dv.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
            res = bmesh.ops.create_cone(bm_rb, cap_ends=True, cap_tris=False, segments=7, radius1=r, radius2=r * 0.92, depth=ln)
            mid = (a + b) * 0.5
            for v in res["verts"]:
                v.co = (qrot @ v.co) + mid

        # (a) 24 long horizontal bridge-deck rebar rods spanning/hanging wildly across the shattered deck gap!
        for k in range(24):
            y_bar = rng.uniform(-1.35, 1.35)
            z_bar = rng.uniform(4.25, 5.15)
            side = -1.0 if k % 2 == 0 else 1.0
            x_start = 0.30 + side * rng.uniform(1.65, 2.35)
            p0 = Vector((x_start + side * 0.35, y_bar, z_bar))
            p1 = Vector((x_start - side * rng.uniform(0.55, 1.35), y_bar + rng.uniform(-0.18, 0.18), z_bar - rng.uniform(0.05, 0.45)))
            p2 = p1 + Vector((-side * rng.uniform(0.30, 0.75), rng.uniform(-0.22, 0.22), -rng.uniform(0.35, 0.95)))
            add_rod(p0, p1, 0.028)
            add_rod(p1, p2, 0.025)

        # (b) 60 jagged pier/arch fracture rebar rods bursting out from broken concrete faces!
        for pos, bdir in exposed_anchors[:60]:
            p0 = pos - bdir * 0.20
            p1 = pos + bdir * rng.uniform(0.45, 1.05) + Vector((rng.uniform(-0.18, 0.18), rng.uniform(-0.16, 0.16), rng.uniform(-0.25, 0.12)))
            p2 = p1 + Vector((rng.uniform(-0.24, 0.24), rng.uniform(-0.20, 0.20), rng.uniform(-0.55, -0.14)))
            add_rod(p0, p1, 0.024)
            add_rod(p1, p2, 0.022)

        me_rb = bpy.data.meshes.new("ExposedRebar")
        bm_rb.to_mesh(me_rb); bm_rb.free()
        ob_rb = bpy.data.objects.new("ExposedRebar", me_rb)
        ob_rb.data.materials.append(m_rebar)
        bpy.context.collection.objects.link(ob_rb)

        # 320 Fallen Angular Concrete Rubble Chunks mounded beneath the blast cavity!
        bm_rub = bmesh.new()
        for k in range(320):
            ang = rng.uniform(0, math.tau)
            rad = (rng.random() ** 0.72) * 4.4
            rx = 0.30 + math.cos(ang) * rad
            ry = math.sin(ang) * rad * 0.85
            mound_h = 1.05 * math.exp(-(rad * rad) / 4.2)
            sz_b = rng.uniform(0.09, 0.38) * (1.0 - 0.35 * (rad / 4.4))
            rz = max(sz_b * 0.32, mound_h * rng.uniform(0.35, 1.02))
            rot_m = Euler((rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28))).to_matrix().to_4x4()
            res = bmesh.ops.create_icosphere(bm_rub, subdivisions=1, radius=sz_b)
            sx_r, sy_r, sz_r = rng.uniform(0.65, 1.5), rng.uniform(0.65, 1.5), rng.uniform(0.42, 0.95)
            for v in res["verts"]:
                v.co.x *= sx_r; v.co.y *= sy_r; v.co.z *= sz_r
                v.co = (rot_m @ v.co) + Vector((rx, ry, rz))
        me_rub = bpy.data.meshes.new("RubblePile")
        bm_rub.to_mesh(me_rub); bm_rub.free()
        ob_rub = bpy.data.objects.new("RubblePile", me_rub)
        ob_rub.data.materials.append(m_frac)
        bpy.context.collection.objects.link(ob_rub)

    # 3. Moody Low-Sun Overcast Atmospheric Sky + Volumetric Backlit Concrete Dust Shafts (@jay4291)
    world = bpy.data.worlds.new("OvercastRuinWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    wnt = world.node_tree; wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    sky = wnt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_elevation = math.radians(14.5 if add_mist_dust else 22.0)
    sky.sun_rotation = math.radians(215.0 if add_mist_dust else 48.0)  # Backlit golden-slate rim shafts in Panel D!
    sky.air_density = 2.4
    sky.dust_density = 3.8 if add_mist_dust else 1.8
    bg.inputs["Strength"].default_value = 0.42 if add_mist_dust else 0.38
    wnt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    wnt.links.new(bg.outputs[0], wout.inputs[0])

    if add_mist_dust:
        # Noise-modulated heterogeneous demolition dust clouds + volumetric sun shafts piercing the shattered cavity!
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.3, 0.5, 2.8))
        vbox = bpy.context.active_object
        vbox.scale = (24.0, 26.0, 6.2)
        bpy.ops.object.transform_apply(scale=True)
        vm = bpy.data.materials.new("DemolitionDustVol")
        vm.use_nodes = True
        vnt = vm.node_tree; vnt.nodes.clear()
        vout = vnt.nodes.new("ShaderNodeOutputMaterial")
        pv = vnt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Color"].default_value = (0.78, 0.74, 0.68, 1.0)
        pv.inputs["Anisotropy"].default_value = 0.62
        geom = vnt.nodes.new("ShaderNodeNewGeometry")
        sep = vnt.nodes.new("ShaderNodeSeparateXYZ")
        vnt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
        h_fade = vnt.nodes.new("ShaderNodeMapRange")
        h_fade.inputs["From Min"].default_value = 0.0; h_fade.inputs["From Max"].default_value = 5.4
        h_fade.inputs["To Min"].default_value = 0.032; h_fade.inputs["To Max"].default_value = 0.004
        h_fade.clamp = True
        vnt.links.new(sep.outputs["Z"], h_fade.inputs["Value"])
        vnoise = vnt.nodes.new("ShaderNodeTexNoise")
        vnoise.inputs["Scale"].default_value = 0.45; vnoise.inputs["Detail"].default_value = 4.0
        vnt.links.new(geom.outputs["Position"], vnoise.inputs["Vector"])
        mul = vnt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
        vnt.links.new(h_fade.outputs["Result"], mul.inputs[0])
        vnt.links.new(vnoise.outputs["Fac"], mul.inputs[1])
        vnt.links.new(mul.outputs["Value"], pv.inputs["Density"])
        vnt.links.new(pv.outputs[0], vout.inputs[1])
        vbox.data.materials.append(vm)

    # 4. Dramatic Low-Angle Architectural 34mm Camera
    cam_d = bpy.data.cameras.new("RuinCam")
    cam_d.lens = 34.0
    cam_o = bpy.data.objects.new("RuinCam", cam_d)
    cam_o.location = Vector((-4.6, -10.2, 2.25))
    cam_o.rotation_euler = (Vector((0.30, 0.0, 2.85)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o

    bpy.context.scene.render.filepath = str(OUT_DIR / f"panel_{regime}.png")
    bpy.ops.render.render(write_still=True)


def main() -> None:
    t0 = time.time()
    regimes = ["A_intact", "B_fractured", "C_rebar_rubble", "D_mist_dust"]
    imgs = {}
    metrics: dict[str, object] = {"study": 46, "panels": {}}

    for r in regimes:
        rt0 = time.time()
        build_ruin_scene(r)
        im = Image.open(OUT_DIR / f"panel_{r}.png").convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        grad = float(np.abs(np.diff(luma, axis=1)).mean() + np.abs(np.diff(luma, axis=0)).mean())
        metrics["panels"][r] = {
            "mean_luma": round(float(luma.mean()), 4),
            "mean_grad": round(grad, 5),
            "render_sec": round(time.time() - rt0, 2),
        }
        imgs[r] = im
        print(f"[Study 46] {r}: luma={luma.mean():.4f} grad={grad:.5f} ({metrics['panels'][r]['render_sec']}s)")

    w, h = imgs["A_intact"].size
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
        "Study #46 (Blender 4.2 Cycles OptiX) — Procedural Concrete Destruction, Structural Rusty Rebar & Dust Volumetrics",
        fill=(238, 244, 252),
        font=fh,
    )
    items = [
        (imgs["A_intact"], (pad, hdr_h + pad), "A. Intact Sterile Concrete Viaduct (Flat CAD · Zero Fracture)"),
        (imgs["B_fractured"], (pad * 2 + w, hdr_h + pad), "B. Organic Spherical Destruction Field + Jagged Concrete Spall Fracture"),
        (imgs["C_rebar_rubble"], (pad, hdr_h + pad * 2 + h), "C. + 84 Structural Rusty Rebar Cage Rods + 320 Fallen Rubble Chunks"),
        (imgs["D_mist_dust"], (pad * 2 + w, hdr_h + pad * 2 + h), "D. Backlit Demolition Sun-Shafts + Heterogeneous Dust Volume"),
    ]
    for im, (px, py), lbl in items:
        plate.paste(im, (px, py))
        draw.rectangle([px, py + h - 30, px + w, py + h], fill=(9, 13, 19))
        draw.text((px + 10, py + h - 24), lbl, fill=(238, 245, 252), font=fl)

    plate.save(OUT_DIR / "study46_ab_comparison.png")
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "study46_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Study 46] Complete:", json.dumps(metrics))


if __name__ == "__main__":
    main()
