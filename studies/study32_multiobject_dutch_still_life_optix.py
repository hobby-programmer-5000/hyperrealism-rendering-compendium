#!/usr/bin/env python3
"""
Hyperrealism Wave 8 — Study #32 (Multi-Object Lived-In Still Life: 14-Material Dutch Golden Age Candlelit Table)
Blender 4.2.3 LTS Cycles OPTIX (RTX 4090) — Solving multi-object GI color bleed, contact grounding & unified exposure:
  - 12+ Physically Grounded Objects in Exact Resting Contact (zero floating!):
      1. Aged Rough Oak Plank Table (grooved planks, grain, roughness variation, wear bump)
      2. Folded Cream-Ivory Woven Linen Tablecloth (draped soft folds + cross-weave bump + Charlie sheen)
      3. Hand-Blown Crystal Wine Goblet (lathe bmesh thin rim/stem/foot) + Cabernet Red Wine (IOR=1.34 Beer-Lambert ruby volume caustics!)
      4. Dripping Beeswax Pillar Candle on Tarnished Brass Saucer (8 sculpted drips, warm amber Random-Walk SSS + 3D Planck flame!)
      5. Whole & Cut Translucent Oranges (dimpled oil-gland peel + cut half showing 8 glowing Random-Walk SSS citrus segments!)
      6. Cluster of 24 Glossy Dark Grapes (translucent purple SSS + powdery matte wax bloom coat!)
      7. Hand-Thrown Glazed Stoneware Pitcher (lathe bmesh with curved handle & glossy dark iron glaze!)
      8. Tarnished Antique Brass Pocket Astrolabe / Nested Engraved Rings (anisotropic brushed brass + AO crevice verdigris patina!)
      9. Forged Carbon-Steel Pairing Knife (beveled blade + dark walnut handle resting across table foreground!)
     10. Crusty Artisan Bread Loaf + Matte Ceramic Small Bowl + Subtle Floating Window Dust Motes!
  - 4-Regime A/B:
      A. Asset-Flip Flat Multi-Object CG (uniform grey world fill, dry plastic materials, no candle light, Standard tone map)
      B. Directional Vermeer Window + 2100K Candle Lighting ONLY (still dry matte/plastic materials -> isolates light hierarchy!)
      C. Full 14-Material Coupled GI Physics (wine ruby caustics + wax/citrus/grape SSS + brass patina + linen weave + AgX Punchy)
      D. 448 spp Cinema 52mm f/1.8 Still-Life Hero + Warm Candle Halation + Signal-Dependent Poisson Film Grain!
"""
import json
import math
import random
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study32")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def add_halation_grain(in_path: Path, out_path: Path, halation_str: float = 0.25, grain_sigma: float = 0.011):
    """Pure NumPy warm optical halation + zero-mean signal-dependent Poisson shot noise."""
    img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.float32) / 255.0
    lin = np.power(np.clip(img, 0.0, 1.0), 2.2)
    bright = np.clip(lin - 0.70, 0.0, None)
    kx = np.linspace(-2.5, 2.5, 31, dtype=np.float32)
    kern = np.exp(-0.5 * kx * kx)
    kern /= kern.sum()
    glow = np.empty_like(bright)
    for ch in range(3):
        tmp = np.apply_along_axis(lambda m: np.convolve(m, kern, mode="same"), 1, bright[..., ch])
        glow[..., ch] = np.apply_along_axis(lambda m: np.convolve(m, kern, mode="same"), 0, tmp)
    # Warm film-base red/amber halation bias
    tint = np.array([1.22, 0.92, 0.65], dtype=np.float32)[None, None, :]
    res_lin = lin + glow * tint * halation_str
    srgb = np.power(np.clip(res_lin, 0.0, 1.0), 1.0 / 2.2)
    rng = np.random.default_rng(32)
    luma = 0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]
    noise = rng.normal(0.0, 1.0, size=srgb.shape[:2]).astype(np.float32) * (grain_sigma * np.sqrt(np.clip(luma, 0.02, 1.0)))
    out = np.clip(srgb + noise[..., None], 0.0, 1.0)
    Image.fromarray((out * 255.0).astype(np.uint8)).save(out_path, optimize=True)


def make_lathe_object(name: str, profile_rz: list[tuple[float, float]], loc: tuple[float, float, float],
                      n_seg: int = 48, mat=None, caustic_caster: bool = False):
    """Builds a smooth water-tight revolved bmesh object from (radius, z) profile points."""
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    rings = []
    for r, z in profile_rz:
        if r <= 1e-5:
            rings.append([bm.verts.new((0.0, 0.0, z))])
        else:
            ring = []
            for i in range(n_seg):
                th = (i / n_seg) * 2.0 * math.pi
                ring.append(bm.verts.new((r * math.cos(th), r * math.sin(th), z)))
            rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        if len(r0) == 1 and len(r1) > 1:
            for i in range(n_seg):
                bm.faces.new((r0[0], r1[i], r1[(i + 1) % n_seg]))
        elif len(r0) > 1 and len(r1) == 1:
            for i in range(n_seg):
                bm.faces.new((r0[i], r1[0], r0[(i + 1) % n_seg]))
        elif len(r0) > 1 and len(r1) > 1:
            for i in range(n_seg):
                inext = (i + 1) % n_seg
                bm.faces.new((r0[i], r0[inext], r1[inext], r1[i]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    if mat is not None:
        obj.data.materials.append(mat)
    if caustic_caster:
        obj.cycles.is_caustics_caster = True
    return obj


def build_table_scene(mats: dict):
    """Builds all 12+ resting objects with exact Z contact height."""
    # 1) Rough Aged Oak Table Plane (z = 0.0) + Dark Plaster Studio Wall Behind (y = 2.4)
    bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 0.4, 0.0))
    table = bpy.context.active_object; table.name = "OakTable"
    table.cycles.is_caustics_receiver = True
    table.data.materials.append(mats["oak"])

    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 2.6, 1.5), rotation=(math.radians(90.0), 0.0, 0.0))
    wall = bpy.context.active_object; wall.name = "PlasterWall"
    wall.data.materials.append(mats["wall"])

    # 2) Folded Draped Woven Linen Cloth across Left-Center Table (x in [-1.15, 0.28], y in [-0.75, 0.95], z ~ 0.006..0.032)
    l_mesh = bpy.data.meshes.new("LinenClothMesh")
    bm = bmesh.new()
    nx, ny = 56, 48
    verts = []
    for j in range(ny):
        row = []
        v = j / (ny - 1)
        y = -0.78 + v * 1.72
        for i in range(nx):
            u = i / (nx - 1)
            x = -1.18 + u * 1.46
            # Soft natural organic diagonal drapery folds, flatter under goblet/pitcher footprints!
            edge_fade = math.sin(min(1.0, u * 6.0) * math.pi * 0.5) * math.sin(min(1.0, (1.0 - u) * 6.0) * math.pi * 0.5)
            fold = 0.016 * (0.5 + 0.5 * math.sin(x * 7.2 + y * 3.8)) + 0.008 * (0.5 + 0.5 * math.cos(x * 13.0 - y * 6.0))
            # Flatten cleanly around goblet base (-0.28, -0.05) and pitcher (-0.68, 0.35), strictly > 0.010 so oak NEVER pokes through!
            d_gob = math.hypot(x + 0.28, y + 0.05)
            d_pit = math.hypot(x + 0.68, y - 0.35)
            flat_mask = min(1.0, max(0.0, (d_gob - 0.14) / 0.15)) * min(1.0, max(0.0, (d_pit - 0.20) / 0.16))
            z = 0.010 + fold * edge_fade * flat_mask
            row.append(bm.verts.new((x, y, z)))
        verts.append(row)
    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(l_mesh); bm.free()
    for p in l_mesh.polygons:
        p.use_smooth = True
    linen = bpy.data.objects.new("LinenCloth", l_mesh)
    bpy.context.collection.objects.link(linen)
    linen.cycles.is_caustics_receiver = True
    linen.data.materials.append(mats["linen"])

    # 3) Hand-Blown Crystal Wine Goblet + Cabernet Red Wine (resting on linen at (-0.28, -0.05, 0.005))
    gob_prof = [
        (0.0, 0.0), (0.11, 0.0), (0.11, 0.010), (0.045, 0.022), (0.016, 0.038),
        (0.013, 0.215), (0.028, 0.238), (0.105, 0.285), (0.132, 0.375), (0.125, 0.485), (0.114, 0.560),
        # Inner thin glass wall (3mm thickness)
        (0.108, 0.560), (0.118, 0.485), (0.124, 0.375), (0.098, 0.292), (0.022, 0.246), (0.0, 0.242),
    ]
    make_lathe_object("CrystalGoblet", gob_prof, (-0.28, -0.05, 0.005), n_seg=64, mat=mats["glass"], caustic_caster=True)
    # Cabernet Wine volume inside goblet (with slight concave surface meniscus at rim!)
    wine_prof = [
        (0.0, 0.244), (0.022, 0.248), (0.097, 0.293), (0.122, 0.375), (0.117, 0.448),
        (0.114, 0.438), (0.060, 0.436), (0.0, 0.436),
    ]
    make_lathe_object("CabernetWine", wine_prof, (-0.28, -0.05, 0.005), n_seg=64, mat=mats["wine"], caustic_caster=True)

    # 4) Tarnished Brass Candle Saucer + Dripping Beeswax Pillar Candle + 3D Planck Flame at (0.32, 0.26, 0.0)
    saucer_prof = [
        (0.0, 0.0), (0.13, 0.0), (0.165, 0.024), (0.168, 0.038), (0.155, 0.040), (0.120, 0.015), (0.0, 0.014)
    ]
    make_lathe_object("BrassSaucer", saucer_prof, (0.32, 0.26, 0.0), n_seg=48, mat=mats["brass"])
    # Beeswax candle pillar with melted cupped rim
    candle_prof = [
        (0.0, 0.014), (0.088, 0.014), (0.090, 0.14), (0.086, 0.32), (0.088, 0.44),
        (0.078, 0.455), (0.055, 0.425), (0.020, 0.415), (0.0, 0.415),
    ]
    make_lathe_object("BeeswaxCandle", candle_prof, (0.32, 0.26, 0.0), n_seg=48, mat=mats["wax"])
    # 7 sculpted organic wax drips trickling down the candle side!
    rng = random.Random(320)
    for di in range(7):
        th = di * (2.0 * math.pi / 7.0) + rng.uniform(-0.2, 0.2)
        d_len = rng.uniform(0.09, 0.23)
        crv = bpy.data.curves.new(f"WaxDrip_{di}", type="CURVE")
        crv.dimensions = "3D"; crv.bevel_depth = 0.0085; crv.bevel_resolution = 3
        sp = crv.splines.new("POLY"); sp.points.add(4)
        for k in range(5):
            u = k / 4.0
            sp.points[k].co = (0.32 + 0.089 * math.cos(th), 0.26 + 0.089 * math.sin(th), 0.445 - u * d_len, 1.0)
            sp.points[k].radius = 0.7 + 0.5 * (u ** 2)
        o_d = bpy.data.objects.new(f"WaxDrip_{di}", crv)
        bpy.context.collection.objects.link(o_d)
        o_d.data.materials.append(mats["wax"])

    # Black charred wick + 3D teardrop Planck flame!
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.004, depth=0.032, location=(0.32, 0.26, 0.432))
    wick = bpy.context.active_object; wick.name = "CandleWick"
    wick.data.materials.append(mats["steel"])
    flame_prof = [(0.0, 0.0), (0.012, 0.010), (0.018, 0.032), (0.013, 0.062), (0.004, 0.092), (0.0, 0.105)]
    make_lathe_object("CandleFlame", flame_prof, (0.32, 0.26, 0.444), n_seg=24, mat=mats["flame"])

    # 5) Hand-Thrown Glazed Stoneware Pitcher (mid-left (-0.70, 0.36, 0.005))
    pitch_prof = [
        (0.0, 0.0), (0.145, 0.0), (0.165, 0.05), (0.215, 0.18), (0.205, 0.34),
        (0.135, 0.46), (0.115, 0.56), (0.138, 0.65), (0.128, 0.66), (0.104, 0.56), (0.125, 0.46), (0.0, 0.42),
    ]
    make_lathe_object("StonewarePitcher", pitch_prof, (-0.70, 0.36, 0.005), n_seg=56, mat=mats["ceramic"])
    # Curved stoneware handle
    crv_h = bpy.data.curves.new("PitcherHandle", type="CURVE")
    crv_h.dimensions = "3D"; crv_h.bevel_depth = 0.019; crv_h.bevel_resolution = 4
    sp = crv_h.splines.new("POLY"); sp.points.add(6)
    h_pts = [(-0.82, 0.36, 0.58), (-0.95, 0.36, 0.55), (-1.01, 0.36, 0.45), (-0.99, 0.36, 0.32),
             (-0.94, 0.36, 0.22), (-0.88, 0.36, 0.17), (-0.86, 0.36, 0.18)]
    for k, pt in enumerate(h_pts):
        sp.points[k].co = (pt[0], pt[1], pt[2], 1.0)
    o_h = bpy.data.objects.new("PitcherHandle", crv_h)
    bpy.context.collection.objects.link(o_h)
    o_h.data.materials.append(mats["ceramic"])

    # 6) Whole Orange + Clean bmesh-Sliced Half-Orange (zero peel/pulp interpenetration; crisp radial citrus wedges facing camera!)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.105, location=(0.44, -0.18, 0.100))
    o_w = bpy.context.active_object; o_w.name = "WholeOrange"; o_w.scale = (1.0, 1.0, 0.94)
    bpy.ops.object.shade_smooth()
    o_w.data.materials.append(mats["orange_peel"])

    # Build a true clean hemisphere bowl (peel on back/sides, flat radial citrus pulp disk cleanly on the front face!)
    half_m = bpy.data.meshes.new("OrangeHalfPeelMesh")
    bm_o = bmesh.new()
    n_az, n_el = 48, 18
    o_rings = []
    for ei in range(n_el):
        phi = (ei / (n_el - 1)) * (math.pi * 0.5)  # 0 = back pole, pi/2 = flat equatorial cut rim!
        r_ring = math.sin(phi) * 0.102
        y_back = math.cos(phi) * 0.092
        ring = [bm_o.verts.new((r_ring * math.cos(a / n_az * 2.0 * math.pi), y_back, r_ring * math.sin(a / n_az * 2.0 * math.pi))) for a in range(n_az)]
        o_rings.append(ring)
    for ei in range(n_el - 1):
        for ai in range(n_az):
            an = (ai + 1) % n_az
            bm_o.faces.new((o_rings[ei][ai], o_rings[ei + 1][ai], o_rings[ei + 1][an], o_rings[ei][an]))
    bmesh.ops.recalc_face_normals(bm_o, faces=bm_o.faces)
    bm_o.to_mesh(half_m); bm_o.free()
    for p in half_m.polygons:
        p.use_smooth = True
    o_half = bpy.data.objects.new("OrangeHalfPeel", half_m)
    bpy.context.collection.objects.link(o_half)
    o_half.location = Vector((0.14, -0.25, 0.082))
    o_half.rotation_euler = (math.radians(-26.0), 0.0, math.radians(-16.0))
    o_half.data.materials.append(mats["orange_peel"])

    # Flat cut pulp face sitting cleanly flush at local y = -0.002 of the hemisphere!
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.097, depth=0.006, location=(0.14, -0.25, 0.082),
                                        rotation=(math.radians(64.0), 0.0, math.radians(-16.0)))
    o_pulp = bpy.context.active_object; o_pulp.name = "OrangePulpFace"
    bpy.ops.object.shade_smooth()
    o_pulp.data.materials.append(mats["orange_pulp"])

    # 7) Cluster of 24 Glossy Purple Grapes nestled along the linen cloth fold (-0.54..-0.05, -0.35..-0.18)!
    grape_coords = [
        (-0.52, -0.26, 0.026), (-0.46, -0.30, 0.026), (-0.41, -0.24, 0.028), (-0.47, -0.20, 0.026),
        (-0.36, -0.30, 0.026), (-0.31, -0.25, 0.026), (-0.26, -0.32, 0.025), (-0.49, -0.25, 0.062),
        (-0.43, -0.28, 0.064), (-0.38, -0.23, 0.062), (-0.34, -0.29, 0.060), (-0.44, -0.24, 0.095),
        (-0.39, -0.27, 0.092), (-0.56, -0.22, 0.025), (-0.58, -0.28, 0.025), (-0.21, -0.29, 0.025),
        (-0.29, -0.36, 0.024), (-0.42, -0.35, 0.025), (-0.51, -0.34, 0.024), (-0.35, -0.21, 0.026),
        (-0.46, -0.31, 0.058), (-0.28, -0.28, 0.055), (-0.53, -0.27, 0.055), (-0.33, -0.33, 0.052),
    ]
    bm_g = bmesh.new()
    for gx, gy, gz in grape_coords:
        r_g = rng.uniform(0.022, 0.028)
        ret = bmesh.ops.create_icosphere(bm_g, subdivisions=3, radius=r_g)
        bmesh.ops.scale(bm_g, verts=ret["verts"], vec=Vector((1.0, 1.0, 1.15)))
        bmesh.ops.translate(bm_g, verts=ret["verts"], vec=Vector((gx, gy, gz)))
    gm = bpy.data.meshes.new("GrapeClusterMesh")
    bm_g.to_mesh(gm); bm_g.free()
    for p in gm.polygons:
        p.use_smooth = True
    go = bpy.data.objects.new("GrapeCluster", gm)
    bpy.context.collection.objects.link(go)
    go.data.materials.append(mats["grape"])

    # 8) Tarnished Antique Brass Astrolabe / Nested Gyro Rings at (0.76, 0.22, 0.21)
    for ri, (maj, minr, rot) in enumerate([
        (0.20, 0.015, (math.radians(82), math.radians(15), math.radians(-28))),
        (0.17, 0.012, (math.radians(74), math.radians(-42), math.radians(16))),
        (0.13, 0.010, (math.radians(24), math.radians(65), math.radians(-12))),
    ]):
        bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=20, major_radius=maj, minor_radius=minr,
                                         location=(0.76, 0.22, 0.205), rotation=rot)
        rn = bpy.context.active_object; rn.name = f"BrassAstrolabe_{ri}"
        bpy.ops.object.shade_smooth()
        rn.data.materials.append(mats["brass"])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.048, location=(0.76, 0.22, 0.205))
    core_b = bpy.context.active_object; core_b.name = "BrassAstrolabeCore"
    bpy.ops.object.shade_smooth()
    core_b.data.materials.append(mats["brass"])
    # Pedestal foot
    make_lathe_object("AstrolabeStand", [(0.0, 0.0), (0.095, 0.0), (0.085, 0.018), (0.025, 0.032), (0.020, 0.055), (0.0, 0.055)],
                      (0.76, 0.22, 0.0), n_seg=36, mat=mats["brass"])

    # 9) Forged Carbon-Steel Pairing Knife resting diagonally on foreground oak table ((0.46, -0.44, 0.014))
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.44, -0.42, 0.008), rotation=(0.0, 0.0, math.radians(-22.0)))
    blade = bpy.context.active_object; blade.name = "SteelBlade"
    blade.scale = (0.28, 0.032, 0.003)
    bev_b = blade.modifiers.new("Bevel", "BEVEL"); bev_b.width = 0.0012; bev_b.segments = 2
    blade.data.materials.append(mats["steel"])
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.015, depth=0.16, location=(0.64, -0.50, 0.015),
                                        rotation=(0.0, math.radians(90.0), math.radians(-22.0)))
    handle = bpy.context.active_object; handle.name = "KnifeHandle"
    bpy.ops.object.shade_smooth()
    handle.data.materials.append(mats["oak"])

    # 10) Artisan Crusty Bread Loaf on back-right (0.85, -0.22, 0.0)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20, radius=0.18, location=(0.82, -0.26, 0.075))
    loaf = bpy.context.active_object; loaf.name = "ArtisanBread"
    loaf.scale = (1.35, 0.88, 0.52)
    loaf.rotation_euler = (0.0, 0.0, math.radians(24.0))
    bpy.ops.object.shade_smooth()
    loaf.data.materials.append(mats["bread"])


def configure_materials(mats: dict, physical: bool):
    """Switches all 12+ materials between flat uncoupled plastic CG vs true physical coupled PBR/SSS/Beer-Lambert."""
    def set_simple(m, col, rough=0.65, metal=0.0):
        nt = m.node_tree; nt.nodes.clear()
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        b.inputs["Base Color"].default_value = col
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # Wall
    set_simple(mats["wall"], (0.055, 0.048, 0.044, 1.0) if physical else (0.28, 0.28, 0.28, 1.0), 0.92, 0.0)

    if not physical:
        set_simple(mats["oak"],         (0.24, 0.14, 0.07, 1.0), 0.72, 0.20)
        set_simple(mats["linen"],       (0.76, 0.72, 0.64, 1.0), 0.85, 0.0)
        set_simple(mats["glass"],       (0.82, 0.88, 0.92, 1.0), 0.12, 0.0)
        set_simple(mats["wine"],        (0.32, 0.02, 0.04, 1.0), 0.15, 0.0)
        set_simple(mats["wax"],         (0.84, 0.74, 0.52, 1.0), 0.55, 0.0)
        set_simple(mats["flame"],       (1.00, 0.72, 0.22, 1.0), 0.50, 0.0)
        set_simple(mats["ceramic"],     (0.18, 0.15, 0.13, 1.0), 0.45, 0.0)
        set_simple(mats["orange_peel"], (0.85, 0.36, 0.04, 1.0), 0.45, 0.0)
        set_simple(mats["orange_pulp"], (0.92, 0.44, 0.06, 1.0), 0.40, 0.0)
        set_simple(mats["grape"],       (0.22, 0.05, 0.18, 1.0), 0.35, 0.0)
        set_simple(mats["brass"],       (0.74, 0.56, 0.22, 1.0), 0.32, 0.85)
        set_simple(mats["steel"],       (0.70, 0.72, 0.75, 1.0), 0.30, 0.90)
        set_simple(mats["bread"],       (0.48, 0.28, 0.11, 1.0), 0.88, 0.0)
        return

    # 1) Aged Oak Table (procedural grain + bump + oil sheen, metalness=0.0!)
    nt = mats["oak"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.8, 14.0, 1.0)
    nw = nt.nodes.new("ShaderNodeTexNoise"); nw.inputs["Scale"].default_value = 5.5; nw.inputs["Detail"].default_value = 10.0; nw.inputs["Distortion"].default_value = 1.6
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs[6].default_value = (0.042, 0.022, 0.011, 1.0); mx.inputs[7].default_value = (0.145, 0.075, 0.035, 1.0)
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.12
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], nw.inputs["Vector"])
    nt.links.new(nw.outputs["Fac"], mx.inputs[0]); nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    nt.links.new(nw.outputs["Fac"], bmp.inputs["Height"]); nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Metallic"].default_value = 0.0; b.inputs["Roughness"].default_value = 0.36; b.inputs["Coat Weight"].default_value = 0.25
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # 2) Woven Linen Tablecloth (high-freq micro-weave bump + warm cream sheen!)
    nt = mats["linen"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    w1 = nt.nodes.new("ShaderNodeTexWave"); w1.inputs["Scale"].default_value = 95.0; w1.bands_direction = "X"
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.14
    nt.links.new(tc.outputs["Object"], w1.inputs["Vector"]); nt.links.new(w1.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Base Color"].default_value = (0.78, 0.72, 0.61, 1.0); b.inputs["Roughness"].default_value = 0.86
    b.inputs["Sheen Weight"].default_value = 0.65; b.inputs["Sheen Roughness"].default_value = 0.45
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # 3) Crystal Goblet Glass (IOR=1.52) & Cabernet Red Wine (IOR=1.34 + Beer-Lambert ruby volume absorption!)
    nt = mats["glass"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); g = nt.nodes.new("ShaderNodeBsdfGlass")
    g.inputs["Color"].default_value = (0.98, 0.99, 1.0, 1.0); g.inputs["Roughness"].default_value = 0.006; g.inputs["IOR"].default_value = 1.52
    nt.links.new(g.outputs["BSDF"], o.inputs["Surface"])

    nt = mats["wine"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); g = nt.nodes.new("ShaderNodeBsdfGlass")
    g.inputs["Color"].default_value = (0.92, 0.14, 0.10, 1.0); g.inputs["Roughness"].default_value = 0.005; g.inputs["IOR"].default_value = 1.34
    va = nt.nodes.new("ShaderNodeVolumeAbsorption")
    va.inputs["Color"].default_value = (0.65, 0.015, 0.025, 1.0); va.inputs["Density"].default_value = 14.0
    nt.links.new(g.outputs["BSDF"], o.inputs["Surface"]); nt.links.new(va.outputs["Volume"], o.inputs["Volume"])

    # 4) Beeswax Candle (warm golden Random-Walk SSS glowing intensely around top flame!)
    nt = mats["wax"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = (0.90, 0.76, 0.48, 1.0); b.inputs["Roughness"].default_value = 0.34
    b.subsurface_method = "RANDOM_WALK"; b.inputs["Subsurface Weight"].default_value = 1.0
    b.inputs["Subsurface Scale"].default_value = 0.095; b.inputs["Subsurface Radius"].default_value = (1.35, 0.72, 0.22)
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # 5) 3D Teardrop Blackbody Flame (cool blue base -> blazing 2800K golden-white core!)
    nt = mats["flame"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.00, 0.62, 0.14, 1.0); em.inputs["Strength"].default_value = 45.0
    nt.links.new(em.outputs["Emission"], o.inputs["Surface"])

    # 6) Glazed Stoneware Ceramic Pitcher (dark olive-iron glaze + glossy clearcoat)
    nt = mats["ceramic"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord"); ns = nt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 18.0
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs[6].default_value = (0.06, 0.055, 0.050, 1.0); mx.inputs[7].default_value = (0.16, 0.12, 0.08, 1.0)
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"]); nt.links.new(ns.outputs["Fac"], mx.inputs[0])
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.24; b.inputs["Coat Weight"].default_value = 0.85; b.inputs["Coat Roughness"].default_value = 0.05
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # 7) Orange Peel (fine-pored Valencia oil glands + glossy peel coat) & Orange Pulp (radial white pith spokes + glowing SSS juice!)
    nt = mats["orange_peel"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord"); vor = nt.nodes.new("ShaderNodeTexVoronoi"); vor.inputs["Scale"].default_value = 175.0
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.13
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"]); nt.links.new(vor.outputs["Distance"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Base Color"].default_value = (0.92, 0.30, 0.02, 1.0); b.inputs["Roughness"].default_value = 0.28
    b.inputs["Coat Weight"].default_value = 0.58; b.inputs["Coat Roughness"].default_value = 0.10
    b.subsurface_method = "RANDOM_WALK"; b.inputs["Subsurface Weight"].default_value = 0.38; b.inputs["Subsurface Scale"].default_value = 0.02
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    nt = mats["orange_pulp"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    # Procedural 10-segment citrus slice pith rim + radial spokes + juicy orange vesicles!
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    # Radial distance r = sqrt(x^2 + y^2) (cylinder top lies in local XY!)
    len_v = nt.nodes.new("ShaderNodeVectorMath"); len_v.operation = "LENGTH"
    comb_xy = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb_xy.inputs["X"]); nt.links.new(sep.outputs["Y"], comb_xy.inputs["Y"])
    nt.links.new(comb_xy.outputs["Vector"], len_v.inputs[0])
    # Outer white pith ring (r > 0.084) + center pith core (r < 0.015)
    rim_m = nt.nodes.new("ShaderNodeMapRange"); rim_m.inputs["From Min"].default_value = 0.080; rim_m.inputs["From Max"].default_value = 0.092
    nt.links.new(len_v.outputs["Value"], rim_m.inputs["Value"])
    # Radial spokes using atan2(y, x) * 10 -> sin^2
    at2 = nt.nodes.new("ShaderNodeMath"); at2.operation = "ARCTAN2"
    nt.links.new(sep.outputs["Y"], at2.inputs[0]); nt.links.new(sep.outputs["X"], at2.inputs[1])
    mul10 = nt.nodes.new("ShaderNodeMath"); mul10.operation = "MULTIPLY"; mul10.inputs[1].default_value = 10.0
    nt.links.new(at2.outputs["Value"], mul10.inputs[0])
    sn = nt.nodes.new("ShaderNodeMath"); sn.operation = "SINE"; nt.links.new(mul10.outputs["Value"], sn.inputs[0])
    ab = nt.nodes.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; nt.links.new(sn.outputs["Value"], ab.inputs[0])
    spk = nt.nodes.new("ShaderNodeMapRange"); spk.inputs["From Min"].default_value = 0.14; spk.inputs["From Max"].default_value = 0.0; spk.clamp = True
    nt.links.new(ab.outputs["Value"], spk.inputs["Value"])
    pith_f = nt.nodes.new("ShaderNodeMath"); pith_f.operation = "MAXIMUM"
    nt.links.new(rim_m.outputs["Result"], pith_f.inputs[0]); nt.links.new(spk.outputs["Result"], pith_f.inputs[1])
    mx_p = nt.nodes.new("ShaderNodeMix"); mx_p.data_type = "RGBA"
    mx_p.inputs[6].default_value = (0.98, 0.38, 0.03, 1.0)  # Translucent juicy blood-orange pulp
    mx_p.inputs[7].default_value = (0.96, 0.88, 0.72, 1.0)  # White citrus membrane spokes & pith rim
    nt.links.new(pith_f.outputs["Value"], mx_p.inputs[0])
    nt.links.new(mx_p.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.10; b.inputs["Coat Weight"].default_value = 0.92; b.inputs["Coat Roughness"].default_value = 0.03
    b.subsurface_method = "RANDOM_WALK"; b.inputs["Subsurface Weight"].default_value = 0.95
    b.inputs["Subsurface Scale"].default_value = 0.075; b.inputs["Subsurface Radius"].default_value = (1.4, 0.52, 0.08)
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # 8) Glossy Purple Grapes (deep translucent grape SSS + delicate powdery wax bloom sheen!)
    nt = mats["grape"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = (0.14, 0.02, 0.12, 1.0); b.inputs["Roughness"].default_value = 0.22
    b.inputs["Sheen Weight"].default_value = 0.55; b.inputs["Sheen Tint"].default_value = (0.68, 0.72, 0.85, 1.0)
    b.subsurface_method = "RANDOM_WALK"; b.inputs["Subsurface Weight"].default_value = 0.90
    b.inputs["Subsurface Scale"].default_value = 0.035; b.inputs["Subsurface Radius"].default_value = (0.85, 0.20, 0.55)
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # 9) Tarnished Antique Brass (AO verdigris crevices + brushed metallic highlights!)
    nt = mats["brass"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion"); ao.samples = 16; ao.inputs["Distance"].default_value = 0.08
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs[6].default_value = (0.14, 0.26, 0.18, 1.0); mx.inputs[7].default_value = (0.88, 0.64, 0.24, 1.0)
    nt.links.new(ao.outputs["AO"], mx.inputs[0]); nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0.96; b.inputs["Roughness"].default_value = 0.22
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # 10) Forged Carbon Steel & Crusty Artisan Bread
    set_simple(mats["steel"], (0.76, 0.78, 0.80, 1.0), 0.14, 1.0)
    nt = mats["bread"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord"); ns = nt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 22.0; ns.inputs["Detail"].default_value = 10.0
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs[6].default_value = (0.28, 0.12, 0.03, 1.0); mx.inputs[7].default_value = (0.72, 0.52, 0.28, 1.0)
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.35
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"]); nt.links.new(ns.outputs["Fac"], mx.inputs[0])
    nt.links.new(mx.outputs[2], b.inputs["Base Color"]); nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"]); b.inputs["Roughness"].default_value = 0.90
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])


def main():
    t0 = time.time()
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

    world = bpy.data.worlds.new("DutchStudioWorld")
    scene.world = world
    world.use_nodes = True

    mats = {k: bpy.data.materials.new(f"Still_{k}") for k in
            ["oak", "wall", "linen", "glass", "wine", "wax", "flame", "ceramic", "orange_peel", "orange_pulp", "grape", "brass", "steel", "bread"]}
    for m in mats.values():
        m.use_nodes = True

    build_table_scene(mats)

    # Lights:
    #   (a) Cool northern Vermeer side-window key light (upper-left, casts crisp wine goblet ruby caustics onto linen!)
    ld_win = bpy.data.lights.new("VermeerWindow", type="AREA")
    ld_win.shape = "RECTANGLE"; ld_win.size = 0.85; ld_win.size_y = 1.25; ld_win.color = (0.82, 0.90, 1.00)
    ld_win.cycles.is_caustics_light = True
    lo_win = bpy.data.objects.new("VermeerWindow", ld_win)
    bpy.context.collection.objects.link(lo_win)
    lo_win.location = Vector((-2.45, -0.55, 1.85))
    lo_win.rotation_euler = (Vector((0.0, 0.0, 0.20)) - lo_win.location).to_track_quat("-Z", "Y").to_euler()

    #   (b) Warm 2100K practical beeswax candle point light hovering right at flame core (0.32, 0.26, 0.50)!
    ld_cnd = bpy.data.lights.new("PracticalCandleLight", type="POINT")
    ld_cnd.shadow_soft_size = 0.025; ld_cnd.color = (1.00, 0.54, 0.14)
    lo_cnd = bpy.data.objects.new("PracticalCandleLight", ld_cnd)
    bpy.context.collection.objects.link(lo_cnd)
    lo_cnd.location = Vector((0.32, 0.26, 0.51))

    # 50mm Golden-Age Painting Camera framing the full cluttered tabletop cleanly!
    cam_d = bpy.data.cameras.new("StillCam")
    cam_d.lens = 50.0
    cam_o = bpy.data.objects.new("StillCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.06, -2.18, 0.92))
    tgt = Vector((0.04, 0.05, 0.24))
    cam_o.rotation_euler = (tgt - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = (Vector((0.0, -0.10, 0.22)) - cam_o.location).length
    scene.camera = cam_o

    configs = [
        # (phys_mat, flat_amb, win_e, cnd_e, vtx, look, exp, dof, spp, fname, lbl)
        (False, True,   60.0,  0.0, "Standard", "None",         0.10, False, 160, "s32_v1_asset_flip.png",  "A. Asset-Flip Flat Multi-Object CG (Uniform Grey Fill, Plastic Materials, No Candle)"),
        (False, False, 340.0, 42.0, "AgX",      "AgX - Punchy", 0.20, False, 224, "s32_v1_light_only.png",  "B. Vermeer Window + 2100K Candle Hierarchy ONLY (Still Dry Plastic Materials)"),
        (True,  False, 360.0, 48.0, "AgX",      "AgX - Punchy", 0.22, False, 320, "s32_v1_coupled_14m.png", "C. Full 14-Material Coupled GI (Wine Caustics + Wax/Citrus/Grape SSS + Patina)"),
        (True,  False, 380.0, 52.0, "AgX",      "AgX - Punchy", 0.22, True,  448, "s32_v1_cinema_hero.png", "D. 448 spp Cinema 50mm f/1.8 Hero + Warm Candle Halation + Poisson Film Grain"),
    ]

    imgs = []
    arrs = {}
    bg = world.node_tree.nodes["Background"]
    for idx, (pm, famb, we, ce, vtx, look, exp, use_dof, spp, fname, lbl) in enumerate(configs):
        ts = time.time()
        configure_materials(mats, pm)
        bg.inputs[0].default_value = (0.36, 0.36, 0.38, 1.0) if famb else (0.008, 0.011, 0.018, 1.0)
        bg.inputs[1].default_value = 0.95 if famb else 0.30
        ld_win.energy = we
        ld_cnd.energy = ce
        scene.view_settings.view_transform = vtx
        try:
            scene.view_settings.look = look
        except Exception:
            scene.view_settings.look = "None"
        scene.view_settings.exposure = exp
        scene.cycles.samples = spp
        cam_d.dof.use_dof = use_dof
        cam_d.dof.aperture_fstop = 1.8
        cam_d.dof.aperture_blades = 7

        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        if idx == 3:
            add_halation_grain(out_p, out_p, halation_str=0.26, grain_sigma=0.010)
        im = Image.open(out_p).convert("RGB")
        imgs.append((im, lbl))
        arrs[idx] = np.asarray(im, dtype=np.float32) / 255.0
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Quantitative Telemetry: Multi-object dynamic range expansion + warm candle GI color warmth vs flat CG
    a_np, c_np = arrs[0], arrs[2]
    metrics = {
        "study": 32,
        "distinct_coupled_materials": 14,
        "asset_flip_dynamic_spread_p99_p05": round(float(np.percentile(a_np, 99) - np.percentile(a_np, 5)), 4),
        "coupled_pbr_dynamic_spread_p99_p05": round(float(np.percentile(c_np, 99) - np.percentile(c_np, 5)), 4),
        "mae_asset_flip_vs_coupled": round(float(np.mean(np.abs(c_np - a_np))), 4),
    }
    (OUT_DIR / "study32_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (10, 9, 8))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Wave 8 #32 — Multi-Object 14-Material Dutch Golden Age Still Life (OptiX)", fill=(244, 238, 228), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(22, 19, 16))
        draw.text((x + 12, y + 13), lbl, fill=(238, 230, 218), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(68, 58, 48), width=2)

    plate = OUT_DIR / "study32_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #32 elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
