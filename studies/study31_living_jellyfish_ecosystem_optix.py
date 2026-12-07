#!/usr/bin/env python3
"""
Hyperrealism Wave 8 — Study #31 (Living Organism & Micro-Habitat Ecosystem: Bioluminescent Crystal Jellyfish Reef)
Blender 4.2.3 LTS Cycles OPTIX (RTX 4090) — Moving beyond isolated studio primitives into living multi-system biology:
  - 3 anatomically structured Aequorea/Sea-Nettle Medusae (hero foreground + 2 drifting companions):
      * Scalloped 16-lappet double-walled translucent mesoglea bell (Random-Walk SSS + thin-wall Fresnel + glass transmission)
      * 8 internal curved radial gastrovascular canals + glowing amber-coral horseshoe gonad crown
      * 4 spiraling ruffled ribbon oral arms + 28 delicate drifting translucent tentacles
      * 16 marginal 488nm cyan-emerald bioluminescent photophore nodes ringing the bell rim
  - Living Marine Reef Micro-Habitat:
      * Sculpted volcanic reef floor + 18 branching staghorn coral colonies (warm coral-pink & amber Random-Walk SSS)
      * 55 rising refractive air micro-bubbles (relative IOR=0.75 TIR silver pearls) + 140 luminous marine snow specks
      * 14 distant schooling fish silhouettes + 3D anisotropic volumetric ocean scattering with overhead caustic sun shafts!
  - 4-Regime A/B:
      A. Sterile CG Asset Trap (uniform grey fill, opaque plastic bell, no bioluminescence, no ocean volume)
      B. Translucent Glassy Anatomy ONLY (refractive bell & coral geometry, no bioluminescence, no marine volume)
      C. Full Coupled Living Ecosystem (mesoglea SSS + 488nm photophores + coral SSS + 3D ocean volume & caustic rays + AgX)
      D. 512 spp National Geographic Deep-Sea Macro Hero (44mm f/1.8 7-Blade Bokeh + Optical Halation + Poisson Shot Noise)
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

OUT_DIR = Path("/workspace/outputs/study31")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def add_post_halation_grain(in_path: Path, out_path: Path, halation_str: float = 0.24, grain_sigma: float = 0.011):
    """Pure NumPy separable optical halation + signal-dependent zero-mean Poisson shot noise (Study #18 verified)."""
    img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.float32) / 255.0
    lin = np.power(np.clip(img, 0.0, 1.0), 2.2)
    bright = np.clip(lin - 0.68, 0.0, None)
    # Separable Gaussian blur for cyan/amber bioluminescent halation
    k_x = np.linspace(-2.5, 2.5, 29, dtype=np.float32)
    kern = np.exp(-0.5 * k_x * k_x)
    kern /= kern.sum()
    glow = np.empty_like(bright)
    for ch in range(3):
        tmp = np.apply_along_axis(lambda m: np.convolve(m, kern, mode="same"), 1, bright[..., ch])
        glow[..., ch] = np.apply_along_axis(lambda m: np.convolve(m, kern, mode="same"), 0, tmp)
    # Slight warm-cyan optical lens bloom tint
    res_lin = lin + glow * halation_str
    srgb = np.power(np.clip(res_lin, 0.0, 1.0), 1.0 / 2.2)
    rng = np.random.default_rng(31)
    luma = 0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]
    noise = rng.normal(0.0, 1.0, size=srgb.shape[:2]).astype(np.float32) * (grain_sigma * np.sqrt(np.clip(luma, 0.02, 1.0)))
    out = np.clip(srgb + noise[..., None], 0.0, 1.0)
    Image.fromarray((out * 255.0).astype(np.uint8)).save(out_path, optimize=True)


def create_jellyfish(name: str, loc: tuple[float, float, float], rot_deg: tuple[float, float, float],
                     scale: float, mats: dict, seed: int = 1):
    """Constructs a complete multi-part anatomical jellyfish using bmesh & smooth curves."""
    rng = random.Random(seed)
    parent = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(parent)
    parent.location = Vector(loc)
    parent.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    parent.scale = (scale, scale, scale)

    # 1) Double-walled scalloped mesoglea umbrella bell (48 radial x 24 latitude)
    mesh = bpy.data.meshes.new(f"{name}_BellMesh")
    bm = bmesh.new()
    n_u, n_v = 48, 22

    def bell_point(u_idx: int, v_idx: int, inner: bool) -> Vector:
        theta = (u_idx / n_u) * 2.0 * math.pi
        v = v_idx / (n_v - 1)  # 0 = apex, 1 = fluted rim
        # Organic pulsing bell profile: full dome narrowing slightly at margin with 16 scalloped lappets
        scallop = 1.0 + 0.055 * math.cos(16.0 * theta) * (v ** 2.2)
        rib = 1.0 + 0.025 * math.cos(8.0 * theta) * math.sin(v * math.pi)
        r_outer = math.sin(v * math.pi * 0.62) * 0.62 * scallop * rib
        z_outer = math.cos(v * math.pi * 0.62) * 0.48 - 0.04 * math.sin(16.0 * theta) * (v ** 3)
        if inner:
            # Thick jelly apex thinning toward delicate translucent rim
            thick = 0.085 * (1.0 - 0.78 * (v ** 1.3))
            r_in = max(0.002, r_outer * (1.0 - 0.10 * (1.0 - 0.5 * v)))
            z_in = z_outer - thick
            return Vector((r_in * math.cos(theta), r_in * math.sin(theta), z_in))
        return Vector((r_outer * math.cos(theta), r_outer * math.sin(theta), z_outer))

    outer_rings = []
    inner_rings = []
    for vi in range(n_v):
        o_ring = []
        i_ring = []
        for ui in range(n_u):
            o_ring.append(bm.verts.new(bell_point(ui, vi, False)))
            i_ring.append(bm.verts.new(bell_point(ui, vi, True)))
        outer_rings.append(o_ring)
        inner_rings.append(i_ring)

    for vi in range(n_v - 1):
        for ui in range(n_u):
            un = (ui + 1) % n_u
            bm.faces.new((outer_rings[vi][ui], outer_rings[vi + 1][ui], outer_rings[vi + 1][un], outer_rings[vi][un]))
            bm.faces.new((inner_rings[vi][un], inner_rings[vi + 1][un], inner_rings[vi + 1][ui], inner_rings[vi][ui]))
    # Stitch rim margin cleanly
    for ui in range(n_u):
        un = (ui + 1) % n_u
        bm.faces.new((outer_rings[-1][ui], inner_rings[-1][ui], inner_rings[-1][un], outer_rings[-1][un]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    bell_obj = bpy.data.objects.new(f"{name}_Bell", mesh)
    bpy.context.collection.objects.link(bell_obj)
    bell_obj.parent = parent
    bell_obj.data.materials.append(mats["bell"])

    # 2) Internal glowing amber-rose gonad crown + 8 curved radial gastrovascular canals
    crv_canals = bpy.data.curves.new(f"{name}_Canals", type="CURVE")
    crv_canals.dimensions = "3D"
    crv_canals.bevel_depth = 0.014
    crv_canals.bevel_resolution = 3
    for k in range(8):
        th = k * (2.0 * math.pi / 8.0)
        sp = crv_canals.splines.new("POLY")
        sp.points.add(11)
        for j in range(12):
            vv = 0.10 + (j / 11.0) * 0.86
            rr = math.sin(vv * math.pi * 0.62) * 0.56
            zz = math.cos(vv * math.pi * 0.62) * 0.44 - 0.04
            sp.points[j].co = (rr * math.cos(th), rr * math.sin(th), zz, 1.0)
    canals_obj = bpy.data.objects.new(f"{name}_Canals", crv_canals)
    bpy.context.collection.objects.link(canals_obj)
    canals_obj.parent = parent
    canals_obj.data.materials.append(mats["organ"])

    # Central 4-lobe glowing gonad rosette inside upper bell cavity
    for g_idx in range(4):
        th = g_idx * (math.pi * 0.5) + math.pi * 0.25
        bpy.ops.mesh.primitive_torus_add(
            major_segments=24, minor_segments=12, major_radius=0.14, minor_radius=0.048,
            location=(0.11 * math.cos(th), 0.11 * math.sin(th), 0.20),
        )
        gn = bpy.context.active_object
        gn.name = f"{name}_Gonad_{g_idx}"
        gn.scale = (1.0, 0.72, 0.65)
        gn.rotation_euler = (0.0, 0.0, th)
        bpy.ops.object.shade_smooth()
        gn.parent = parent
        gn.data.materials.append(mats["organ"])

    # 3) 4 ruffled helical oral arms (frilled ribbons spiraling gracefully downward!)
    arm_mesh = bpy.data.meshes.new(f"{name}_OralArmsMesh")
    bm_a = bmesh.new()
    for a_i in range(4):
        base_th = a_i * (math.pi * 0.5) + rng.uniform(-0.15, 0.15)
        n_seg = 42
        prev_l = prev_r = None
        for s in range(n_seg):
            u = s / (n_seg - 1)
            z = 0.14 - u * 1.65
            sway_x = 0.16 * math.sin(u * 4.5 + a_i * 1.4) * u + 0.06 * math.cos(base_th)
            sway_y = 0.16 * math.cos(u * 4.0 + a_i * 1.7) * u + 0.06 * math.sin(base_th)
            # Ribbon width tapers toward tip, ruffled high-frequency edge folds!
            half_w = (0.11 * (1.0 - 0.72 * u) + 0.025) * (0.85 + 0.35 * math.sin(u * 26.0 + a_i))
            twist = base_th + u * 5.2
            dx = math.cos(twist) * half_w
            dy = math.sin(twist) * half_w
            ruff = 0.032 * math.sin(u * 38.0 + a_i * 2.1)
            vl = bm_a.verts.new((sway_x - dx, sway_y - dy, z + ruff))
            vr = bm_a.verts.new((sway_x + dx, sway_y + dy, z - ruff))
            if prev_l is not None:
                bm_a.faces.new((prev_l, vl, vr, prev_r))
            prev_l, prev_r = vl, vr
    bmesh.ops.recalc_face_normals(bm_a, faces=bm_a.faces)
    bm_a.to_mesh(arm_mesh)
    bm_a.free()
    for p in arm_mesh.polygons:
        p.use_smooth = True
    arms_obj = bpy.data.objects.new(f"{name}_OralArms", arm_mesh)
    bpy.context.collection.objects.link(arms_obj)
    arms_obj.parent = parent
    arms_obj.data.materials.append(mats["oral_arm"])

    # 4) 28 delicate curved stinging tentacles trailing from bell margin
    crv_t = bpy.data.curves.new(f"{name}_Tentacles", type="CURVE")
    crv_t.dimensions = "3D"
    crv_t.bevel_depth = 0.0042
    crv_t.bevel_resolution = 2
    for t_i in range(28):
        th = (t_i / 28.0) * 2.0 * math.pi + rng.uniform(-0.04, 0.04)
        t_len = rng.uniform(1.35, 2.35)
        phase = rng.uniform(0.0, 6.28)
        sp = crv_t.splines.new("POLY")
        n_pts = 18
        sp.points.add(n_pts - 1)
        r0 = 0.56
        z0 = -0.16
        for j in range(n_pts):
            u = j / (n_pts - 1)
            drift_x = 0.22 * (u ** 1.4) + 0.065 * math.sin(u * 7.5 + phase) * u
            drift_y = 0.075 * math.cos(u * 6.2 + phase) * u
            rr = r0 * (1.0 - 0.18 * u)
            sp.points[j].co = (rr * math.cos(th) + drift_x, rr * math.sin(th) + drift_y, z0 - u * t_len, 1.0)
    tent_obj = bpy.data.objects.new(f"{name}_Tentacles", crv_t)
    bpy.context.collection.objects.link(tent_obj)
    tent_obj.parent = parent
    tent_obj.data.materials.append(mats["tentacle"])

    # 5) 16 marginal 488nm cyan-emerald bioluminescent photophore nodes ringing the bell edge!
    ph_mesh = bpy.data.meshes.new(f"{name}_PhotophoresMesh")
    bm_ph = bmesh.new()
    for p_i in range(16):
        th = (p_i / 16.0) * 2.0 * math.pi
        ret = bmesh.ops.create_icosphere(bm_ph, subdivisions=2, radius=0.018)
        bmesh.ops.translate(bm_ph, verts=ret["verts"], vec=Vector((0.58 * math.cos(th), 0.58 * math.sin(th), -0.15)))
    bm_ph.to_mesh(ph_mesh)
    bm_ph.free()
    ph_obj = bpy.data.objects.new(f"{name}_Photophores", ph_mesh)
    bpy.context.collection.objects.link(ph_obj)
    ph_obj.parent = parent
    ph_obj.data.materials.append(mats["photophore"])

    return parent


def build_reef_habitat(mats: dict):
    """Builds volcanic reef seabed, 18 branching staghorn coral colonies, 55 bubbles, 140 marine snow, 14 distant fish."""
    rng = random.Random(310)

    # 1) Sculpted deep-reef volcanic seabed terrain (z ~ -1.85)
    mesh = bpy.data.meshes.new("ReefBedMesh")
    bm = bmesh.new()
    nx, ny = 48, 36
    verts = []
    for j in range(ny):
        row = []
        y = -1.5 + (j / (ny - 1)) * 11.0
        for i in range(nx):
            x = -6.5 + (i / (nx - 1)) * 13.0
            # Gentle valley in center, rocky reef ledges rising on left/right and background!
            ridge = 0.55 * math.exp(-((x + 2.8) ** 2) / 3.5) + 0.65 * math.exp(-((x - 3.0) ** 2) / 4.0)
            back_rise = 0.45 * max(0.0, (y - 3.5) / 5.0)
            und = 0.14 * math.sin(x * 1.4 + y * 0.9) + 0.08 * math.cos(x * 2.9 - y * 2.2)
            z = -1.85 + ridge + back_rise + und
            row.append(bm.verts.new((x, y, z)))
        verts.append(row)
    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    bed = bpy.data.objects.new("ReefSeabed", mesh)
    bpy.context.collection.objects.link(bed)
    bed.data.materials.append(mats["seabed"])

    # 2) 18 Branching Staghorn Coral Colonies (smooth beveled 3D organic branching curves!)
    crv_c1 = bpy.data.curves.new("CoralPinkColony", type="CURVE")
    crv_c1.dimensions = "3D"; crv_c1.bevel_depth = 0.042; crv_c1.bevel_resolution = 3
    crv_c2 = bpy.data.curves.new("CoralAmberColony", type="CURVE")
    crv_c2.dimensions = "3D"; crv_c2.bevel_depth = 0.036; crv_c2.bevel_resolution = 3

    coral_sites = [
        (-2.4, 0.8, -1.45), (-1.9, 1.7, -1.55), (-2.8, 2.5, -1.35), (-1.4, 3.2, -1.65),
        ( 2.2, 1.0, -1.40), ( 1.8, 2.1, -1.52), ( 2.8, 2.8, -1.30), ( 1.3, 3.5, -1.62),
        (-0.5, 4.2, -1.65), ( 0.6, 4.5, -1.60), (-2.1, 4.8, -1.30), ( 2.4, 5.0, -1.25),
        (-3.2, 1.4, -1.28), ( 3.1, 1.6, -1.22), (-1.1, 1.1, -1.72), ( 1.1, 1.2, -1.70),
        ( 0.0, 2.8, -1.78), (-0.8, 5.6, -1.45),
    ]
    for c_idx, (cx, cy, cz) in enumerate(coral_sites):
        target_crv = crv_c1 if c_idx % 2 == 0 else crv_c2
        n_branches = rng.randint(5, 8)
        for _ in range(n_branches):
            ang = rng.uniform(0.0, 6.28)
            tilt = rng.uniform(0.20, 0.72)
            h_br = rng.uniform(0.45, 0.95)
            sp = target_crv.splines.new("POLY")
            sp.points.add(5)
            for k in range(6):
                u = k / 5.0
                r_s = math.sin(tilt) * h_br * u
                bx = cx + r_s * math.cos(ang) + 0.06 * math.sin(u * 5.0 + c_idx)
                by = cy + r_s * math.sin(ang) + 0.06 * math.cos(u * 4.5 + c_idx)
                bz = cz + math.cos(tilt) * h_br * u
                sp.points[k].co = (bx, by, bz, 1.0)
                sp.points[k].radius = 1.0 - 0.58 * u

    for cname, crv, mkey in [("CoralPink", crv_c1, "coral_pink"), ("CoralAmber", crv_c2, "coral_amber")]:
        co = bpy.data.objects.new(cname, crv)
        bpy.context.collection.objects.link(co)
        co.data.materials.append(mats[mkey])

    # 3) 55 Rising Refractive Air Micro-Bubbles + 140 Luminous Marine Snow Plankton Specks
    bm_bub = bmesh.new()
    for _ in range(55):
        rad = rng.uniform(0.012, 0.042)
        pos = Vector((rng.uniform(-2.6, 2.6), rng.uniform(-0.8, 4.2), rng.uniform(-1.5, 1.6)))
        ret = bmesh.ops.create_icosphere(bm_bub, subdivisions=2, radius=rad)
        bmesh.ops.translate(bm_bub, verts=ret["verts"], vec=pos)
    bub_m = bpy.data.meshes.new("AirBubblesMesh")
    bm_bub.to_mesh(bub_m); bm_bub.free()
    for p in bub_m.polygons:
        p.use_smooth = True
    bub_o = bpy.data.objects.new("AirBubbles", bub_m)
    bpy.context.collection.objects.link(bub_o)
    bub_o.data.materials.append(mats["bubble"])

    bm_sn = bmesh.new()
    for _ in range(140):
        rad = rng.uniform(0.005, 0.013)
        pos = Vector((rng.uniform(-3.4, 3.4), rng.uniform(-1.0, 5.5), rng.uniform(-1.4, 2.0)))
        ret = bmesh.ops.create_icosphere(bm_sn, subdivisions=1, radius=rad)
        bmesh.ops.translate(bm_sn, verts=ret["verts"], vec=pos)
    sn_m = bpy.data.meshes.new("MarineSnowMesh")
    bm_sn.to_mesh(sn_m); bm_sn.free()
    sn_o = bpy.data.objects.new("MarineSnow", sn_m)
    bpy.context.collection.objects.link(sn_o)
    sn_o.data.materials.append(mats["marine_snow"])

    # 4) 14 Distant Schooling Bioluminescent Fish Silhouettes curving in upper-right reef distance!
    bm_f = bmesh.new()
    for fi in range(14):
        fx = 1.45 + fi * 0.14 + rng.uniform(-0.18, 0.18)
        fy = 4.2 + rng.uniform(-0.7, 1.2)
        fz = 0.65 + 0.35 * math.sin(fi * 0.45) + rng.uniform(-0.15, 0.15)
        ret = bmesh.ops.create_icosphere(bm_f, subdivisions=2, radius=0.055)
        bmesh.ops.scale(bm_f, verts=ret["verts"], vec=Vector((1.8, 0.35, 0.65)))
        bmesh.ops.translate(bm_f, verts=ret["verts"], vec=Vector((fx, fy, fz)))
    f_m = bpy.data.meshes.new("FishSchoolMesh")
    bm_f.to_mesh(f_m); bm_f.free()
    for p in f_m.polygons:
        p.use_smooth = True
    f_o = bpy.data.objects.new("FishSchool", f_m)
    bpy.context.collection.objects.link(f_o)
    f_o.data.materials.append(mats["fish"])


def configure_materials(mats: dict, regime: str):
    """
    regime == 'sterile': opaque rubbery plastic bell, dead matte corals, zero bioluminescence
    regime == 'glassy': translucent refractive bell & corals, still zero bioluminescence
    regime == 'coupled' or 'hero': full mesoglea Random-Walk SSS + transmission + 488nm cyan & warm amber bioluminescence!
    """
    is_sterile = (regime == "sterile")
    is_bio = regime in ("coupled", "hero")

    # 1) Jellyfish Mesoglea Bell
    nt = mats["bell"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if is_sterile:
        bsdf.inputs["Base Color"].default_value = (0.58, 0.72, 0.80, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.38
        bsdf.inputs["Transmission Weight"].default_value = 0.0
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    else:
        # Thin-wall Fresnel grazing bioluminescent rim + deep mesoglea transmission & Random-Walk SSS!
        lw = nt.nodes.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.32
        mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
        mx.inputs[6].default_value = (0.38, 0.82, 0.96, 1.0)  # Center translucent aqua
        mx.inputs[7].default_value = (0.12, 0.96, 1.00, 1.0)  # Grazing electric cyan-blue rim
        nt.links.new(lw.outputs["Fresnel"], mx.inputs[0])
        nt.links.new(mx.outputs[2], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.07
        bsdf.inputs["IOR"].default_value = 1.36  # Mesoglea biological IOR (~1.36)
        bsdf.inputs["Transmission Weight"].default_value = 0.84
        bsdf.inputs["Coat Weight"].default_value = 0.60
        bsdf.inputs["Coat Roughness"].default_value = 0.03
        if is_bio:
            bsdf.subsurface_method = "RANDOM_WALK"
            bsdf.inputs["Subsurface Weight"].default_value = 0.28
            bsdf.inputs["Subsurface Scale"].default_value = 0.14
            bsdf.inputs["Subsurface Radius"].default_value = (0.25, 0.85, 1.15)
            # Subtle bioluminescent Fresnel edge glow along mesoglea bell rim!
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (0.06, 0.78, 1.00, 1.0)
            em_mul = nt.nodes.new("ShaderNodeMath"); em_mul.operation = "MULTIPLY"
            em_mul.inputs[1].default_value = 1.85
            nt.links.new(lw.outputs["Facing"], em_mul.inputs[0])
            nt.links.new(em_mul.outputs["Value"], em.inputs["Strength"])
            add = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(bsdf.outputs["BSDF"], add.inputs[0])
            nt.links.new(em.outputs["Emission"], add.inputs[1])
            nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
        else:
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 2) Internal Radial Canals & Gonad Crown (warm rose-amber bioluminescence inside cool cyan bell!)
    nt = mats["organ"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.95, 0.34, 0.18, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.35
    if is_bio:
        bsdf.inputs["Emission Color"].default_value = (1.00, 0.38, 0.14, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 5.5
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 3) Ruffled Oral Arms (translucent magenta-peach delicate ribbons with soft internal glow!)
    nt = mats["oral_arm"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.96, 0.42, 0.56, 1.0) if not is_sterile else (0.72, 0.48, 0.52, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.24
    if not is_sterile:
        bsdf.inputs["Transmission Weight"].default_value = 0.55
        bsdf.inputs["Subsurface Weight"].default_value = 0.65
        bsdf.inputs["Subsurface Scale"].default_value = 0.08
    if is_bio:
        bsdf.inputs["Emission Color"].default_value = (1.00, 0.32, 0.52, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.65
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 4) Trailing Stinging Tentacles
    nt = mats["tentacle"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.45, 0.86, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.20
    if not is_sterile:
        bsdf.inputs["Transmission Weight"].default_value = 0.70
    if is_bio:
        bsdf.inputs["Emission Color"].default_value = (0.14, 0.75, 1.0, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.25
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 5) 488nm Marginal Photophore Nodes
    nt = mats["photophore"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if is_bio:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (0.12, 1.00, 0.88, 1.0)
        em.inputs["Strength"].default_value = 26.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    else:
        bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bs.inputs["Base Color"].default_value = (0.4, 0.6, 0.6, 1.0)
        nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])

    # 6) Branching Staghorn Corals (Random-Walk SSS warm pink & golden amber)
    for key, col, rad in [
        ("coral_pink", (0.86, 0.24, 0.30, 1.0), (1.0, 0.32, 0.38)),
        ("coral_amber", (0.88, 0.48, 0.14, 1.0), (1.1, 0.55, 0.18)),
    ]:
        nt = mats[key].node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bs.inputs["Base Color"].default_value = col
        bs.inputs["Roughness"].default_value = 0.52
        if not is_sterile:
            bs.subsurface_method = "RANDOM_WALK"
            bs.inputs["Subsurface Weight"].default_value = 0.85
            bs.inputs["Subsurface Scale"].default_value = 0.12
            bs.inputs["Subsurface Radius"].default_value = rad
        nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])

    # 7) Volcanic Seabed (procedural rock bump + coral algae mottling), Rising Bubbles (IOR=0.75 TIR), Marine Snow, Fish
    nt = mats["seabed"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 6.5; ns.inputs["Detail"].default_value = 10.0
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs[6].default_value = (0.028, 0.042, 0.052, 1.0); mx.inputs[7].default_value = (0.075, 0.088, 0.078, 1.0)
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.42
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], mx.inputs[0]); nt.links.new(mx.outputs[2], bs.inputs["Base Color"])
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"]); nt.links.new(bmp.outputs["Normal"], bs.inputs["Normal"])
    bs.inputs["Roughness"].default_value = 0.84
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])

    nt = mats["bubble"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    gl = nt.nodes.new("ShaderNodeBsdfGlass")
    gl.inputs["Color"].default_value = (0.94, 0.99, 1.0, 1.0)
    gl.inputs["Roughness"].default_value = 0.01
    gl.inputs["IOR"].default_value = 0.750  # Air bubble inside water (1.0 / 1.333 -> authentic TIR silver rim!)
    nt.links.new(gl.outputs["BSDF"], out.inputs["Surface"])

    nt = mats["marine_snow"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Base Color"].default_value = (0.55, 0.88, 0.95, 1.0)
    if is_bio:
        bs.inputs["Emission Color"].default_value = (0.28, 0.82, 0.96, 1.0)
        bs.inputs["Emission Strength"].default_value = 1.8
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])

    nt = mats["fish"].node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Base Color"].default_value = (0.18, 0.44, 0.58, 1.0)
    bs.inputs["Metallic"].default_value = 0.75
    bs.inputs["Roughness"].default_value = 0.18
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])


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
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 12
    scene.cycles.transmission_bounces = 10
    scene.cycles.volume_bounces = 2
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("MarineWorld")
    scene.world = world
    world.use_nodes = True

    mats = {k: bpy.data.materials.new(f"Mat_{k}") for k in
            ["bell", "organ", "oral_arm", "tentacle", "photophore", "coral_pink", "coral_amber", "seabed", "bubble", "marine_snow", "fish"]}
    for m in mats.values():
        m.use_nodes = True

    # Build 3 jellyfish (Hero foreground-left, Companion mid-right, Distant upper-center!)
    create_jellyfish("HeroMedusa",      (-0.32, 0.25, 0.42), ( 14.0, -18.0,  15.0), 1.05, mats, seed=11)
    create_jellyfish("CompanionMedusa", ( 1.42, 2.35, 0.65), (-10.0,  22.0, -35.0), 0.72, mats, seed=22)
    create_jellyfish("DistantMedusa",   (-1.65, 3.60, 1.05), (  8.0, -12.0,  50.0), 0.52, mats, seed=33)
    build_reef_habitat(mats)

    # 3D Volumetric Ocean Scattering Tank enclosing the camera-to-reef scene (creates visible underwater god-ray shafts!)
    bpy.ops.mesh.primitive_cube_add(size=18.0, location=(0.0, 2.5, 0.0))
    vol_box = bpy.context.active_object
    vol_box.name = "OceanWaterVolume"
    m_vol = bpy.data.materials.new("OceanVolumeMat")
    m_vol.use_nodes = True
    vol_box.data.materials.append(m_vol)

    # Overhead sunlit caustic spotlights slicing diagonally down through the ocean volume!
    lights = []
    for idx, (loc, tgt, ener, ang_d, col) in enumerate([
        ((-2.2, 1.5, 5.5), (-0.1, 0.8, -1.4), 11500.0, 15.0, (0.45, 0.94, 1.00)),
        (( 1.8, 2.8, 5.6), ( 0.7, 2.1, -1.4),  8500.0, 14.0, (0.40, 0.90, 1.00)),
        ((-0.2, 4.4, 5.8), ( 0.2, 3.3, -1.2),  6800.0, 18.0, (0.35, 0.86, 1.00)),
    ]):
        ld = bpy.data.lights.new(f"CausticShaft_{idx}", type="SPOT")
        ld.energy = ener; ld.spot_size = math.radians(ang_d); ld.spot_blend = 0.55; ld.shadow_soft_size = 0.16; ld.color = col
        lo = bpy.data.objects.new(f"CausticShaft_{idx}", ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()
        lights.append(ld)

    # Subtle cyan-blue bioluminescent fill point light (diffuse/volume only — hidden from glossy bell specular so zero white orb!)
    ld_bio = bpy.data.lights.new("HeroBioGlow", type="POINT")
    ld_bio.energy = 24.0; ld_bio.shadow_soft_size = 0.12; ld_bio.color = (0.14, 0.88, 1.0)
    lo_bio = bpy.data.objects.new("HeroBioGlow", ld_bio)
    bpy.context.collection.objects.link(lo_bio)
    lo_bio.location = Vector((-0.32, 0.25, -0.35))
    lo_bio.visible_glossy = False
    lo_bio.visible_transmission = False

    # 44mm underwater cinema lens framing the full hero jellyfish + companion medusae + reef corals below!
    cam_d = bpy.data.cameras.new("MarineCam")
    cam_d.lens = 44.0
    cam_o = bpy.data.objects.new("MarineCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.08, -3.55, -0.08))
    tgt_c = Vector((0.05, 0.65, -0.05))
    cam_o.rotation_euler = (tgt_c - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = (Vector((-0.32, 0.25, 0.20)) - cam_o.location).length
    scene.camera = cam_o

    configs = [
        ("sterile", False, "Standard", "None",         0.0,  False, 160, "s31_v1_sterile_cg.png",   "A. Sterile CG Creature Asset (Flat Fill, Opaque Plastic Bell, No Water Volume)"),
        ("glassy",  False, "AgX",      "AgX - Punchy", 0.15, False, 224, "s31_v1_glassy_only.png",  "B. Refractive Mesoglea & Coral SSS ONLY (No Bioluminescence, No Marine Volume)"),
        ("coupled", True,  "AgX",      "AgX - Punchy", 0.25, False, 320, "s31_v1_coupled_eco.png",  "C. Full Living Ecosystem (SSS + 488nm Photophores + 3D Caustic Volume + Snow)"),
        ("hero",    True,  "AgX",      "AgX - Punchy", 0.25, True,  448, "s31_v1_natgeo_hero.png",  "D. 448 spp Deep-Sea Macro Hero (44mm f/1.8 7-Blade Bokeh + Halation + Grain)"),
    ]

    imgs = []
    arrs = {}
    for idx, (reg, vol_on, vtx, look, exp, use_dof, spp, fname, lbl) in enumerate(configs):
        ts = time.time()
        configure_materials(mats, reg)
        bg = world.node_tree.nodes["Background"]
        if reg == "sterile":
            bg.inputs[0].default_value = (0.14, 0.22, 0.28, 1.0)
            bg.inputs[1].default_value = 1.10
            ld_bio.energy = 0.0
        else:
            bg.inputs[0].default_value = (0.004, 0.022, 0.048, 1.0)
            bg.inputs[1].default_value = 0.65
            ld_bio.energy = 32.0 if vol_on else 0.0

        # Toggle 3D Ocean Volumetric Scattering Medium (anisotropic Mie forward scatter g=0.68 + marine cyan absorption!)
        ntv = m_vol.node_tree; ntv.nodes.clear()
        ov = ntv.nodes.new("ShaderNodeOutputMaterial")
        if vol_on:
            pv = ntv.nodes.new("ShaderNodeVolumePrincipled")
            pv.inputs["Color"].default_value = (0.14, 0.64, 0.84, 1.0)
            pv.inputs["Density"].default_value = 0.056
            pv.inputs["Anisotropy"].default_value = 0.78
            pv.inputs["Absorption Color"].default_value = (0.04, 0.22, 0.34, 1.0)
            ntv.links.new(pv.outputs["Volume"], ov.inputs["Volume"])
        vol_box.hide_render = (not vol_on)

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
        if reg == "hero":
            add_post_halation_grain(out_p, out_p, halation_str=0.26, grain_sigma=0.010)
        im = Image.open(out_p).convert("RGB")
        imgs.append((im, lbl))
        arrs[idx] = np.asarray(im, dtype=np.float32) / 255.0
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Quantitative Telemetry: Hero bell bioluminescent dynamic contrast + volumetric scatter depth gradient
    c_np = arrs[2]
    a_np = arrs[0]
    metrics = {
        "study": 31,
        "sterile_p99_p05_contrast": round(float(np.percentile(a_np, 99) - np.percentile(a_np, 5)), 4),
        "coupled_p99_p05_contrast": round(float(np.percentile(c_np, 99) - np.percentile(c_np, 5)), 4),
        "coupled_cyan_blue_dominance": round(float(np.mean(c_np[..., 2]) / max(float(np.mean(c_np[..., 0])), 1e-4)), 3),
        "mae_sterile_vs_coupled": round(float(np.mean(np.abs(c_np - a_np))), 4),
    }
    (OUT_DIR / "study31_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (6, 10, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Wave 8 #31 — Living Bioluminescent Jellyfish & Coral Reef Ecosystem (OptiX)", fill=(238, 244, 248), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(12, 20, 30))
        draw.text((x + 12, y + 13), lbl, fill=(230, 238, 246), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(42, 68, 92), width=2)

    plate = OUT_DIR / "study31_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #31 elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
