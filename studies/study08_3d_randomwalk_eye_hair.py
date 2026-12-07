#!/usr/bin/env python3
"""
Hyperrealism Study #08 (cm Biological Uncanny Valley Culmination) — RunPod RTX 4090 Blender 4.2 Cycles OPTIX
True 3D Multi-Layer Gullstrand Eye + Random-Walk SSS Skin/Sclera + 3D Curved Eyelashes (Principled Hair BSDF):
  - Actual 3D Corneal Lens Dome (R=7.7mm, IOR=1.376, refractive shadow caustics caster)
  - Actual 3D Concave Displaced Iris Stroma (collagen trabeculae + collarette + Crypts of Fuchs)
  - Actual 3D Sclera Eyeball with Random-Walk Hemoglobin SSS & Episcleral Capillaries
  - Actual 3D Sculpted Orbital Eyelids with Supratarsal Crease, Waterline & Random-Walk Dermal SSS
  - 200+ Actual 3D Tapered Clumped Eyelash Curves shaded with Chiang/Huang Principled Hair BSDF!
  - 4 A/B Panels including a dramatic 3/4 Oblique Macro Profile proving true 3D corneal dome parallax!
"""
import math
import random
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study08")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_eye_geometry():
    """Build true 3D Gullstrand anatomical eye (1 Blender unit = 10 mm) with ZERO stair-stepped seams!"""
    # 1) Sclera Eyeball built via optical-axis polar revolution (EXACT circular limbus hole r = 0.585!)
    n_seg, n_rings = 144, 56
    r_sc = 1.22
    r_lim = 0.585
    th_lim = math.asin(r_lim / r_sc)  # exact polar angle from -Y optical axis!
    s_verts, s_faces = [], []
    for ir in range(n_rings + 1):
        th = th_lim + (math.pi - th_lim) * (ir / n_rings)
        rr = r_sc * math.sin(th)
        yy = -r_sc * math.cos(th)
        for ia in range(n_seg):
            a = ia * 2.0 * math.pi / n_seg
            s_verts.append((rr * math.cos(a), yy, rr * math.sin(a)))
    for ir in range(n_rings):
        for ia in range(n_seg):
            ia2 = (ia + 1) % n_seg
            s_faces.append((ir * n_seg + ia, ir * n_seg + ia2, (ir + 1) * n_seg + ia2, (ir + 1) * n_seg + ia))
    sm = bpy.data.meshes.new("ScleraMesh")
    sm.from_pydata(s_verts, [], s_faces)
    sm.update()
    sclera = bpy.data.objects.new("Sclera", sm)
    bpy.context.collection.objects.link(sclera)
    for p in sm.polygons:
        p.use_smooth = True

    # 2) Protruding Gullstrand Corneal Lens Dome via optical-axis polar revolution (EXACT circular join at r=0.585!)
    r_cor = 0.77
    y_lim = -math.sqrt(r_sc * r_sc - r_lim * r_lim)  # -1.0706
    y_c_center = y_lim + math.sqrt(r_cor * r_cor - r_lim * r_lim)  # -0.5700 -> front vertex at -1.3400!
    th_cor_max = math.asin(r_lim / r_cor)
    c_verts = [(0.0, y_c_center - r_cor, 0.0)]  # apex vertex 0
    c_faces = []
    n_cr = 32
    for ir in range(1, n_cr + 1):
        th = th_cor_max * (ir / n_cr)
        rr = r_cor * math.sin(th)
        yy = y_c_center - r_cor * math.cos(th)
        for ia in range(n_seg):
            a = ia * 2.0 * math.pi / n_seg
            c_verts.append((rr * math.cos(a), yy, rr * math.sin(a)))
    for ia in range(n_seg):
        ia2 = (ia + 1) % n_seg
        c_faces.append((0, 1 + ia2, 1 + ia))
    for ir in range(1, n_cr):
        r0 = 1 + (ir - 1) * n_seg
        r1 = 1 + ir * n_seg
        for ia in range(n_seg):
            ia2 = (ia + 1) % n_seg
            c_faces.append((r0 + ia, r0 + ia2, r1 + ia2, r1 + ia))
    cm = bpy.data.meshes.new("CorneaMesh")
    cm.from_pydata(c_verts, [], c_faces)
    cm.update()
    cornea = bpy.data.objects.new("CorneaDome", cm)
    bpy.context.collection.objects.link(cornea)
    for p in cm.polygons:
        p.use_smooth = True
    cornea.cycles.is_caustics_caster = True

    # 3) True 3D Concave Displaced Iris Disc (seated 3.6 mm behind corneal vertex -> y = -0.972)
    n_ang, n_rad = 180, 48
    r_pupil, r_limbus = 0.205, 0.595
    verts = []
    faces = []
    uvs = []
    for ir in range(n_rad + 1):
        u = ir / n_rad
        r = r_pupil + u * (r_limbus - r_pupil)
        for ia in range(n_ang):
            a = ia * 2.0 * math.pi / n_ang
            # Physical 3D fibrous trabeculae + collarette ridge + crypts displacement!
            col_r = 0.30 + 0.065 * math.sin(13.0 * a) + 0.025 * math.cos(23.0 * a)
            collarette = math.exp(-((u - col_r) / 0.065) ** 2)
            fib = 0.5 * math.sin(32.0 * a + 2.5 * math.sin(7.0 * a + u * 5.0)) + 0.3 * math.sin(78.0 * a - u * 4.0)
            crypt = max(0.0, math.sin(9.0 * a + 1.2) * math.sin(u * 9.5 + 0.4)) * (1.0 - abs(u - 0.5) * 1.8)
            disp = 0.022 * collarette + 0.014 * fib - 0.028 * max(crypt, 0.0)
            # Gentle concave conical slope (pupil slightly forward of limbus)
            y_pos = -0.975 + 0.075 * u - disp
            verts.append((r * math.cos(a), y_pos, r * math.sin(a)))
            uvs.append((0.5 + 0.5 * (r / r_limbus) * math.cos(a), 0.5 + 0.5 * (r / r_limbus) * math.sin(a)))

    for ir in range(n_rad):
        for ia in range(n_ang):
            ia2 = (ia + 1) % n_ang
            v0 = ir * n_ang + ia
            v1 = ir * n_ang + ia2
            v2 = (ir + 1) * n_ang + ia2
            v3 = (ir + 1) * n_ang + ia
            faces.append((v0, v1, v2, v3))

    im = bpy.data.meshes.new("Iris3DMesh")
    im.from_pydata(verts, [], faces)
    im.update()
    iris = bpy.data.objects.new("Iris3D", im)
    bpy.context.collection.objects.link(iris)
    for p in im.polygons:
        p.use_smooth = True
    iris.cycles.is_caustics_receiver = True

    # 4) Jet-Black Posterior Pupil Cavity Backing
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.45, location=(0, -0.58, 0))
    pupil_bg = bpy.context.active_object
    pupil_bg.name = "PupilCavity"
    m_blk = bpy.data.materials.new("AbyssBlack")
    m_blk.use_nodes = True
    m_blk.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    m_blk.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 1.0
    m_blk.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0
    pupil_bg.data.materials.append(m_blk)

    # 5) SILKY-SMOOTH POLAR RADIAL 3D EYELID ORBITAL MASK (ZERO stair-stepping — exact almond contour!)
    def lid_curves(x):
        xn, xt = -1.00, 0.98
        u = max(0.0, min(1.0, (x - xn) / (xt - xn)))
        z_up = 0.50 * (max(math.sin((u ** 0.84) * math.pi), 0.0) ** 0.78) + (u - 0.5) * 0.072 - 0.01
        z_lo = -0.42 * (max(math.sin((u ** 1.16) * math.pi), 0.0) ** 0.88) + (u - 0.5) * 0.072 - 0.01
        return z_up, z_lo, xn, xt

    n_th, n_rad_l = 180, 40
    l_verts, l_faces = [], []
    for ir in range(n_rad_l + 1):
        # Smooth radial expansion from exact almond aperture margin (t=0) outward to outer orbital cheek/brow (t=1)!
        t = (ir / n_rad_l) ** 1.35
        for ia in range(n_th):
            # Parameterize exact upper (ia < n_th/2) and lower (ia >= n_th/2) almond margin smoothly!
            ang = ia * 2.0 * math.pi / n_th
            cx = math.cos(ang)
            sz = math.sin(ang)
            u_m = 0.5 * (1.0 + cx)
            x_ap = -1.00 + u_m * 1.98
            z_up, z_lo, _, _ = lid_curves(x_ap)
            z_ap = z_up if sz >= 0.0 else z_lo
            # Outward radial direction from eye center
            x = x_ap + (2.45 * cx - x_ap) * t
            z = z_ap + (1.85 * sz - z_ap) * t

            r2 = x * x + z * z
            y_sph = -math.sqrt(max(1.29**2 - min(r2, 1.46), 0.08))
            y_ext = -0.74 + 0.14 * math.exp(-((z - 0.95) / 0.55) ** 2) - 0.16 * math.exp(-((z + 1.05) / 0.65) ** 2)
            w_orb = math.exp(-r2 / 2.3)
            y = y_sph * w_orb + y_ext * (1.0 - w_orb)

            # Deep natural supratarsal upper eyelid crease fold!
            if sz > 0.05 and -1.15 < x < 1.15:
                crease_z = z_up + 0.25 + 0.03 * math.sin(x * 2.4)
                cf = max(0.0, 1.0 - abs(x) / 1.18) * min(1.0, sz * 3.0)
                crease = cf * math.exp(-((z - crease_z) / 0.052) ** 2)
                y += 0.095 * crease

            # Gently curled anatomical eyelid margin (tucks slightly inward right at the waterline!)
            if ir == 0:
                y += 0.085
            elif ir == 1:
                y += 0.025
            else:
                lip = math.exp(-t * 14.0)
                y -= 0.032 * lip

            l_verts.append((x, y, z))

    for ir in range(n_rad_l):
        for ia in range(n_th):
            ia2 = (ia + 1) % n_th
            l_faces.append((ir * n_th + ia, ir * n_th + ia2, (ir + 1) * n_th + ia2, (ir + 1) * n_th + ia))

    lm = bpy.data.meshes.new("EyelidsMesh")
    lm.from_pydata(l_verts, [], l_faces)
    lm.update()
    lids = bpy.data.objects.new("Eyelids", lm)
    bpy.context.collection.objects.link(lids)
    for p in lm.polygons:
        p.use_smooth = True
    mod_sol = lids.modifiers.new("LidThickness", "SOLIDIFY")
    mod_sol.thickness = 0.16
    mod_sol.offset = 1.0

    # 6) 220+ ACTUAL 3D TAPERED CLUMPED CURVED EYELASHES (Upper 160 + Lower 60!)
    rng = random.Random(77)
    curve_data = bpy.data.curves.new("Eyelashes3D", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0115
    curve_data.bevel_resolution = 2
    curve_data.use_fill_caps = True

    def add_lash_spline(root, ctrl1, ctrl2, tip, r_root=1.0):
        sp = curve_data.splines.new("BEZIER")
        sp.bezier_points.add(2)  # 3 control points
        pts = [root, ctrl1, tip]
        radii = [r_root, r_root * 0.55, 0.08]
        for k, bp in enumerate(sp.bezier_points):
            bp.co = pts[k]
            bp.radius = radii[k]
            bp.handle_left_type = "AUTO"
            bp.handle_right_type = "AUTO"

    # Upper lashes: 3 organic staggered rows curving forward (-Y), slightly down, then sweeping UP (+Z) & OUTWARD (+X)!
    for idx in range(155):
        u = 0.07 + 0.87 * (idx / 154.0) + rng.uniform(-0.008, 0.008)
        u = max(0.06, min(0.95, u))
        x0 = -1.02 + u * 2.02
        z_up, z_lo, xn, xt = lid_curves(x0)
        r2 = x0 * x0 + z_up * z_up
        y0 = -math.sqrt(max(1.30**2 - min(r2, 1.48), 0.06)) - 0.045 + rng.uniform(-0.018, 0.018)
        z0 = z_up + rng.uniform(0.0, 0.025)
        arch = math.sin((u ** 1.15) * math.pi)
        length = (0.18 + 0.34 * arch) * rng.uniform(0.75, 1.25)
        # Organic macro clumping pull
        clump = 0.045 * math.sin(u * 26.0 * math.pi)
        sweep_x = (u - 0.25) * 0.36 + clump + rng.uniform(-0.05, 0.05)
        root = Vector((x0, y0, z0))
        mid = Vector((x0 + sweep_x * length * 0.45, y0 - length * 0.72, z0 + length * 0.14))
        tip = Vector((x0 + sweep_x * length * 1.15, y0 - length * 0.82, z0 + length * 0.92))
        add_lash_spline(root, mid, mid, tip, r_root=rng.uniform(0.75, 1.15))

    # Lower lashes: delicate sparser downward-curving hairs
    for idx in range(62):
        u = 0.16 + 0.76 * (idx / 61.0) + rng.uniform(-0.012, 0.012)
        u = max(0.14, min(0.93, u))
        x0 = -1.02 + u * 2.02
        z_up, z_lo, xn, xt = lid_curves(x0)
        r2 = x0 * x0 + z_lo * z_lo
        y0 = -math.sqrt(max(1.30**2 - min(r2, 1.48), 0.06)) - 0.042
        z0 = z_lo - 0.032
        length = (0.09 + 0.14 * math.sin(u * math.pi)) * rng.uniform(0.75, 1.25)
        sweep_x = (u - 0.28) * 0.28 + rng.uniform(-0.04, 0.04)
        root = Vector((x0, y0, z0))
        mid = Vector((x0 + sweep_x * length * 0.5, y0 - length * 0.65, z0 - length * 0.32))
        tip = Vector((x0 + sweep_x * length * 1.05, y0 - length * 0.58, z0 - length * 0.95))
        add_lash_spline(root, mid, mid, tip, r_root=rng.uniform(0.45, 0.72))

    lashes = bpy.data.objects.new("Eyelashes3D", curve_data)
    bpy.context.collection.objects.link(lashes)

    # 7) Wet Tear Meniscus Ribbon along lower eyelid margin (IOR=1.337)
    t_curve = bpy.data.curves.new("TearMeniscus", type="CURVE")
    t_curve.dimensions = "3D"
    t_curve.bevel_depth = 0.022
    t_curve.bevel_resolution = 4
    sp = t_curve.splines.new("POLY")
    n_t = 40
    sp.points.add(n_t - 1)
    for k in range(n_t):
        u = 0.05 + 0.90 * (k / (n_t - 1))
        x0 = -1.02 + u * 2.02
        _, z_lo, _, _ = lid_curves(x0)
        y0 = -math.sqrt(max(1.22**2 - min(x0 * x0 + z_lo * z_lo, 1.40), 0.06)) - 0.015
        sp.points[k].co = (x0, y0, z_lo + 0.016, 1.0)
    tear = bpy.data.objects.new("TearMeniscus", t_curve)
    bpy.context.collection.objects.link(tear)

    return sclera, cornea, iris, lids, lashes, tear


def build_materials(phenotype: str = "hazel", full_physics: bool = True):
    # 1) Cornea & Tear Meniscus (Gullstrand n=1.376 glass dome)
    m_cornea = bpy.data.materials.new(f"Cornea_{phenotype}_{full_physics}")
    m_cornea.use_nodes = True
    nt = m_cornea.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if full_physics:
        glass = nt.nodes.new("ShaderNodeBsdfGlass")
        glass.inputs["Color"].default_value = (0.995, 0.998, 1.0, 1.0)
        glass.inputs["Roughness"].default_value = 0.004
        glass.inputs["IOR"].default_value = 1.376  # Exact Gullstrand corneal refractive index!
        nt.links.new(glass.outputs["BSDF"], out.inputs["Surface"])
    else:
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        nt.links.new(trans.outputs["BSDF"], out.inputs["Surface"])

    # 2) Fibrous 3D Iris Stroma Shader (Pheomelanin Collarette + Tyndall Emerald/Hazel OR Deep Eumelanin Brown!)
    m_iris = bpy.data.materials.new(f"Iris_{phenotype}_{full_physics}")
    m_iris.use_nodes = True
    nt = m_iris.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.42
    if full_physics:
        bsdf.inputs["Subsurface Weight"].default_value = 0.35
        bsdf.inputs["Subsurface Scale"].default_value = 0.025
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.72, 0.38)
        bsdf.subsurface_method = "RANDOM_WALK"

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    # Radial distance r = length(x, z)
    comb_xz = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb_xz.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb_xz.inputs["Y"])
    r_len = nt.nodes.new("ShaderNodeVectorMath"); r_len.operation = "LENGTH"
    nt.links.new(comb_xz.outputs["Vector"], r_len.inputs[0])

    # Normalized u in [0, 1] from pupil (0.205) to limbus (0.595)
    u_map = nt.nodes.new("ShaderNodeMapRange")
    u_map.inputs["From Min"].default_value = 0.205
    u_map.inputs["From Max"].default_value = 0.595
    u_map.clamp = True
    nt.links.new(r_len.outputs["Value"], u_map.inputs["Value"])

    # Radial fibrous noise (stretched along radius!)
    norm_xz = nt.nodes.new("ShaderNodeVectorMath"); norm_xz.operation = "NORMALIZE"
    nt.links.new(comb_xz.outputs["Vector"], norm_xz.inputs[0])
    n_fib = nt.nodes.new("ShaderNodeTexNoise")
    n_fib.inputs["Scale"].default_value = 14.0
    n_fib.inputs["Detail"].default_value = 12.0
    n_fib.inputs["Roughness"].default_value = 0.65
    nt.links.new(norm_xz.outputs["Vector"], n_fib.inputs["Vector"])

    # Color ramp across radial u (perturbed by fibers)
    add_u = nt.nodes.new("ShaderNodeMath"); add_u.operation = "ADD"
    mul_f = nt.nodes.new("ShaderNodeMath"); mul_f.operation = "MULTIPLY"
    mul_f.inputs[1].default_value = 0.16
    nt.links.new(n_fib.outputs["Fac"], mul_f.inputs[0])
    nt.links.new(u_map.outputs["Result"], add_u.inputs[0])
    nt.links.new(mul_f.outputs["Value"], add_u.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.04
    cr.elements[1].position = 0.96
    if phenotype == "hazel":
        cr.elements[0].color = (0.36, 0.16, 0.025, 1.0)     # Golden amber collarette
        e1 = cr.elements.new(0.32); e1.color = (0.42, 0.22, 0.04, 1.0)
        e2 = cr.elements.new(0.56); e2.color = (0.07, 0.21, 0.16, 1.0)  # Emerald-teal Tyndall stroma
        e3 = cr.elements.new(0.84); e3.color = (0.03, 0.09, 0.13, 1.0)  # Slate-blue outer ring
        cr.elements[-1].color = (0.01, 0.02, 0.03, 1.0)     # Dark limbal ring
    else:
        cr.elements[0].color = (0.14, 0.045, 0.010, 1.0)    # Deep chestnut eumelanin
        e1 = cr.elements.new(0.38); e1.color = (0.18, 0.065, 0.016, 1.0)
        e2 = cr.elements.new(0.75); e2.color = (0.075, 0.024, 0.006, 1.0)
        cr.elements[-1].color = (0.012, 0.006, 0.004, 1.0)
    nt.links.new(add_u.outputs["Value"], ramp.inputs["Fac"])

    # Modulate brightness by fibrous stroma streaks
    mix_f = nt.nodes.new("ShaderNodeMix"); mix_f.data_type = "RGBA"; mix_f.blend_type = "MULTIPLY"
    mix_f.inputs["Factor"].default_value = 0.65
    nt.links.new(ramp.outputs["Color"], mix_f.inputs["A"])
    nt.links.new(n_fib.outputs["Fac"], mix_f.inputs["B"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.75
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(n_fib.outputs["Fac"], bump.inputs["Height"])

    nt.links.new(mix_f.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 3) Sclera Material (Random-Walk Hemoglobin SSS + Wet Coat + Pink Vascular Corners!)
    m_sclera = bpy.data.materials.new(f"Sclera_{full_physics}")
    m_sclera.use_nodes = True
    nt = m_sclera.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    abs_x = nt.nodes.new("ShaderNodeMath"); abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])
    corner = nt.nodes.new("ShaderNodeMapRange")
    corner.inputs["From Min"].default_value = 0.62
    corner.inputs["From Max"].default_value = 1.05
    corner.clamp = True
    nt.links.new(abs_x.outputs["Value"], corner.inputs["Value"])

    # Fine episcleral vein texture via Voronoi edge distance
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 7.5
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    vein_m = nt.nodes.new("ShaderNodeMapRange")
    vein_m.inputs["From Min"].default_value = 0.0
    vein_m.inputs["From Max"].default_value = 0.045
    vein_m.inputs["To Min"].default_value = 1.0
    vein_m.inputs["To Max"].default_value = 0.0
    vein_m.clamp = True
    nt.links.new(vor.outputs["Distance"], vein_m.inputs["Value"])

    vein_corner = nt.nodes.new("ShaderNodeMath"); vein_corner.operation = "MULTIPLY"
    nt.links.new(vein_m.outputs["Result"], vein_corner.inputs[0])
    nt.links.new(corner.outputs["Result"], vein_corner.inputs[1])

    mix_sc = nt.nodes.new("ShaderNodeMix"); mix_sc.data_type = "RGBA"
    mix_sc.inputs["A"].default_value = (0.76, 0.72, 0.68, 1.0)
    mix_sc.inputs["B"].default_value = (0.64, 0.30, 0.27, 1.0)
    nt.links.new(corner.outputs["Result"], mix_sc.inputs["Factor"])

    mix_v = nt.nodes.new("ShaderNodeMix"); mix_v.data_type = "RGBA"
    mix_v.inputs["B"].default_value = (0.48, 0.07, 0.06, 1.0)
    nt.links.new(vein_corner.outputs["Value"], mix_v.inputs["Factor"])
    nt.links.new(mix_sc.outputs["Result"], mix_v.inputs["A"])

    if full_physics:
        nt.links.new(mix_v.outputs["Result"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.035
        bsdf.inputs["IOR"].default_value = 1.35
        bsdf.inputs["Subsurface Weight"].default_value = 0.85
        bsdf.inputs["Subsurface Scale"].default_value = 0.065
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.42, 0.28)
        bsdf.subsurface_method = "RANDOM_WALK"
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.012
        bsdf.inputs["Coat IOR"].default_value = 1.35
    else:
        bsdf.inputs["Base Color"].default_value = (0.85, 0.85, 0.85, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.70
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 4) Eyelid Skin Material (True 3D Random-Walk Dermal SSS + Multi-Scale Skin Pores + Sebum Coat!)
    m_skin = bpy.data.materials.new(f"Skin_{full_physics}")
    m_skin.use_nodes = True
    nt = m_skin.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    n_mottle = nt.nodes.new("ShaderNodeTexNoise")
    n_mottle.inputs["Scale"].default_value = 4.5
    n_mottle.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], n_mottle.inputs["Vector"])

    n_pores = nt.nodes.new("ShaderNodeTexVoronoi")
    n_pores.inputs["Scale"].default_value = 55.0
    nt.links.new(tc.outputs["Object"], n_pores.inputs["Vector"])

    mix_sk = nt.nodes.new("ShaderNodeMix"); mix_sk.data_type = "RGBA"
    mix_sk.inputs["A"].default_value = (0.48, 0.24, 0.16, 1.0)
    mix_sk.inputs["B"].default_value = (0.62, 0.34, 0.23, 1.0)
    nt.links.new(n_mottle.outputs["Fac"], mix_sk.inputs["Factor"])
    nt.links.new(mix_sk.outputs["Result"], bsdf.inputs["Base Color"])

    if full_physics:
        bsdf.inputs["Roughness"].default_value = 0.44
        bsdf.inputs["IOR"].default_value = 1.40
        bsdf.inputs["Subsurface Weight"].default_value = 1.0
        bsdf.inputs["Subsurface Scale"].default_value = 0.095  # ~1mm real dermal scatter radius!
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18)  # Hemoglobin red transmission!
        bsdf.subsurface_method = "RANDOM_WALK"
        bsdf.inputs["Coat Weight"].default_value = 0.22
        bsdf.inputs["Coat Roughness"].default_value = 0.28
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.22
        bump.inputs["Distance"].default_value = 0.008
        nt.links.new(n_pores.outputs["Distance"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.78
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 5) Chiang/Huang Principled Hair BSDF for 220+ 3D Curved Eyelashes!
    m_hair = bpy.data.materials.new(f"Hair_{full_physics}")
    m_hair.use_nodes = True
    nt = m_hair.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if full_physics:
        hair = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
        hair.parametrization = "MELANIN"
        hair.inputs["Melanin"].default_value = 0.88  # Rich dark espresso-black keratin
        hair.inputs["Melanin Redness"].default_value = 0.25
        hair.inputs["Roughness"].default_value = 0.26
        hair.inputs["Radial Roughness"].default_value = 0.30
        hair.inputs["Coat"].default_value = 0.35
        nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
    else:
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        b.inputs["Base Color"].default_value = (0.04, 0.03, 0.025, 1.0)
        b.inputs["Roughness"].default_value = 0.9
        nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])

    return m_cornea, m_iris, m_sclera, m_skin, m_hair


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
    scene.cycles.transmission_bounces = 10
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.20

    # Dark studio background so pupil reads velvety jet-black beside bright window catchlights!
    world = bpy.data.worlds.new("PortraitStudio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.015, 0.018, 0.024, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55

    objs = build_eye_geometry()

    # High-Contrast Portrait Window Key Softbox + Secondary Cool Rim Softbox!
    def add_softbox(name, loc, target, energy, sx, sy, color, caustic=False):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.color = color
        if caustic:
            ld.cycles.is_caustics_light = True
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        direction = Vector(target) - lo.location
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lo

    add_softbox("PortraitWindowKey", (2.6, -3.2, 2.2), (0, -0.9, 0), 260.0, 1.5, 1.8, (1.0, 0.96, 0.91), caustic=True)
    add_softbox("CoolFillWindow", (-3.2, -2.8, 1.4), (0, -0.9, 0), 58.0, 1.6, 1.2, (0.82, 0.91, 1.0), caustic=False)
    add_softbox("HairRimLight", (0.2, -1.2, 3.5), (0, -1.1, 0.2), 65.0, 2.0, 0.8, (1.0, 0.95, 0.90), caustic=False)

    # 105mm f/3.2 Macro Portrait Camera
    cam_d = bpy.data.cameras.new("MacroEyeCam")
    cam_d.lens = 105.0
    cam_d.dof.use_dof = True
    cam_d.dof.focus_distance = 3.75
    cam_d.dof.aperture_fstop = 4.0
    cam_o = bpy.data.objects.new("MacroEyeCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o

    return scene, cam_o, objs


def set_camera_look(cam_o, loc, target):
    cam_o.location = Vector(loc)
    d = Vector(target) - cam_o.location
    cam_o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_o.data.dof.focus_distance = d.length


def main():
    t0 = time.time()
    scene, cam_o, (sclera, cornea, iris, lids, lashes, tear) = setup_scene()

    shots = [
        ("s8_v1_naive.png",   "hazel", False, (0.0, -7.85, 0.03),  (0.0, -0.95, 0.0), "A. Flat CG Baseline (No Cornea Refraction / No Random-Walk SSS / Matte Lashes)"),
        ("s8_v1_hazel.png",   "hazel", True,  (0.0, -7.85, 0.03),  (0.0, -0.95, 0.0), "B. Full 3D OptiX — Hazel Eye (Gullstrand n=1.376 + Random-Walk SSS + Chiang Hair)"),
        ("s8_v1_brown.png",   "brown", True,  (0.0, -7.85, 0.03),  (0.0, -0.95, 0.0), "C. Full 3D OptiX — Deep Melanin Brown Eye (3D Cornea Caustic + 220 3D Lashes)"),
        ("s8_v1_profile.png", "hazel", True,  (-4.35, -6.20, 0.28),(0.0, -0.95, 0.0), "D. 35-deg Oblique 3D Macro Profile — True Protruding Corneal Dome & Lash Parallax"),
    ]

    imgs = []
    for fname, pheno, full_p, cloc, ctgt, lbl in shots:
        ts = time.time()
        m_cornea, m_iris, m_sclera, m_skin, m_hair = build_materials(pheno, full_p)
        for obj, mat in [(cornea, m_cornea), (tear, m_cornea), (iris, m_iris), (sclera, m_sclera), (lids, m_skin), (lashes, m_hair)]:
            obj.data.materials.clear()
            obj.data.materials.append(mat)
        tear.hide_render = (not full_p)
        set_camera_look(cam_o, cloc, ctgt)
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
    draw.text((pad, 14), "Hyperrealism Study #08 (cm) — True 3D Gullstrand Eye, Random-Walk SSS & Chiang Hair BSDF (Blender OptiX)", fill=(238, 240, 244), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(22, 25, 32))
        draw.text((x + 12, y + 12), lbl, fill=(224, 232, 242), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(58, 65, 78), width=2)

    plate = OUT_DIR / "study08_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #08 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
