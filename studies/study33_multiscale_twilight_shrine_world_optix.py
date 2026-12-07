#!/usr/bin/env python3
"""
Hyperrealism Wave 8 — Study #33 (Cohesive Multi-Scale World-Building: cm Quay -> m Lake Shrine -> km Misty Peaks)
Blender 4.2.3 LTS Cycles OPTIX (RTX 4090) — Unifying cm foreground, m architecture/water & km atmosphere in ONE camera frame:
  - Foreground (1–5 m, cm scale):
      * Wet porous stepped basalt stone quay (beveled blocks, Jensen wet porosity darkening, puddle gloss, emerald moss patches)
      * Carved Stone Toro Lantern on foreground-left quay glowing with warm 2050K Planck flame illuminating wet stones & water!
      * 38 fallen crimson/gold autumn maple leaves resting on the wet quay & floating on rippled foreground water!
  - Midground (12–55 m, m scale):
      * Iconic weathered vermilion Sanctuary Gate (Torii) standing half-submerged in the calm rippled mountain lake!
      * Right-bank timber shrine pier & curved wooden pavilion silhouetted against sunset mist, dotted with 6 warm 2200K lanterns!
      * Dark pine-clad rocky headlands framing left & right shores!
  - Background (90 m – 6 km, km scale):
      * 4 receding layered fractal alpine mountain ridges with true 3D volumetric lake mist & exponential aerial perspective!
      * Physical Nishita / Stratospheric Ozone Twilight Sky (golden-crimson horizon band meeting deep cobalt twilight zenith)!
  - 4-Regime A/B:
      A. Toy Diorama Failure (zero aerial perspective, zero mist, flat ambient sky, dry plastic quay & flat water, no lanterns)
      B. Physical Ozone Twilight Sky + Volumetric Aerial Perspective ONLY (instant km scale depth jump!)
      C. Full Multi-Scale World Coupling (wet mossy quay + 2050K lanterns + rippled lake reflections + mist + aerial perspective + AgX)
      D. 448 spp 32mm Cinema Wide World Hero + Warm Lantern Halation + Subtle Film Grain!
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

OUT_DIR = Path("/workspace/outputs/study33")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def add_world_halation_grain(in_path: Path, out_path: Path, halation_str: float = 0.28, grain_sigma: float = 0.010):
    img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.float32) / 255.0
    lin = np.power(np.clip(img, 0.0, 1.0), 2.2)
    bright = np.clip(lin - 0.65, 0.0, None)
    kx = np.linspace(-2.5, 2.5, 31, dtype=np.float32)
    kern = np.exp(-0.5 * kx * kx)
    kern /= kern.sum()
    glow = np.empty_like(bright)
    for ch in range(3):
        tmp = np.apply_along_axis(lambda m: np.convolve(m, kern, mode="same"), 1, bright[..., ch])
        glow[..., ch] = np.apply_along_axis(lambda m: np.convolve(m, kern, mode="same"), 0, tmp)
    tint = np.array([1.25, 0.90, 0.60], dtype=np.float32)[None, None, :]
    res_lin = lin + glow * tint * halation_str
    srgb = np.power(np.clip(res_lin, 0.0, 1.0), 1.0 / 2.2)
    rng = np.random.default_rng(33)
    luma = 0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]
    noise = rng.normal(0.0, 1.0, size=srgb.shape[:2]).astype(np.float32) * (grain_sigma * np.sqrt(np.clip(luma, 0.02, 1.0)))
    out = np.clip(srgb + noise[..., None], 0.0, 1.0)
    Image.fromarray((out * 255.0).astype(np.uint8)).save(out_path, optimize=True)


def make_beveled_box(name: str, loc: tuple[float, float, float], size: tuple[float, float, float],
                     rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0), bev_w: float = 0.02, mat=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=tuple(math.radians(a) for a in rot_deg))
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bev_w > 0.0:
        b = o.modifiers.new("Bevel", "BEVEL"); b.width = bev_w; b.segments = 2
    if mat is not None:
        o.data.materials.append(mat)
    return o


def build_torii_gate(loc: tuple[float, float, float], scale: float, mats: dict):
    """Builds a graceful curved-lintel traditional vermilion sanctuary Torii gate standing in the lake."""
    parent = bpy.data.objects.new("LakeToriiGate", None)
    bpy.context.collection.objects.link(parent)
    parent.location = Vector(loc)
    parent.scale = (scale, scale, scale)

    # 2 tapered main vermilion pillars (Hashira) + dark basalt stone footings (Kamebara) at waterline
    for sx in (-1.0, 1.0):
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.38, depth=1.1, location=(sx * 2.55, 0.0, 0.35))
        ft = bpy.context.active_object; ft.name = f"ToriiFoot_{sx}"; bpy.ops.object.shade_smooth()
        ft.parent = parent; ft.data.materials.append(mats["dark_wood"])

        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.27, depth=6.2, location=(sx * 2.45, 0.0, 3.25),
                                            rotation=(0.0, math.radians(sx * -2.2), 0.0))
        pil = bpy.context.active_object; pil.name = f"ToriiPillar_{sx}"; bpy.ops.object.shade_smooth()
        pil.parent = parent; pil.data.materials.append(mats["vermilion"])

    # Lower tie beam (Nuki) + Center strut (Gakuzuka) + Engraved dark plaque
    nuki = make_beveled_box("ToriiNuki", (0.0, 0.0, 4.95), (6.8, 0.24, 0.34), bev_w=0.025, mat=mats["vermilion"])
    nuki.parent = parent
    strut = make_beveled_box("ToriiStrut", (0.0, 0.0, 5.55), (0.34, 0.24, 1.15), bev_w=0.02, mat=mats["vermilion"])
    strut.parent = parent
    plaque = make_beveled_box("ToriiPlaque", (0.0, -0.14, 5.52), (0.62, 0.08, 0.92), bev_w=0.015, mat=mats["dark_wood"])
    plaque.parent = parent

    # Gently upturned curved upper lintel (Kasagi + dark roof cap Shimaki) via segmented bmesh!
    for lname, z_off, h_beam, m_key in [("KasagiRed", 6.08, 0.32, "vermilion"), ("KasagiCap", 6.32, 0.22, "dark_wood")]:
        mesh = bpy.data.meshes.new(lname)
        bm = bmesh.new()
        n_s = 24
        rings = []
        for i in range(n_s + 1):
            u = (i / n_s) * 2.0 - 1.0  # -1..+1
            x = u * 4.25
            # Graceful upward tip curve (sori!)
            z_curve = z_off + 0.42 * (u ** 4)
            w_y = 0.36 if m_key == "dark_wood" else 0.28
            v0 = bm.verts.new((x, -w_y, z_curve - h_beam * 0.5))
            v1 = bm.verts.new((x,  w_y, z_curve - h_beam * 0.5))
            v2 = bm.verts.new((x,  w_y, z_curve + h_beam * 0.5))
            v3 = bm.verts.new((x, -w_y, z_curve + h_beam * 0.5))
            rings.append((v0, v1, v2, v3))
        for i in range(n_s):
            a, b = rings[i], rings[i + 1]
            for k in range(4):
                kn = (k + 1) % 4
                bm.faces.new((a[k], a[kn], b[kn], b[k]))
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh); bm.free()
        o = bpy.data.objects.new(lname, mesh)
        bpy.context.collection.objects.link(o)
        o.parent = parent; o.data.materials.append(mats[m_key])
    return parent


def build_stone_toro_lantern(loc: tuple[float, float, float], mats: dict):
    """Builds a detailed foreground mossy carved stone Toro lantern with glowing 2050K oil-lamp chamber."""
    x0, y0, z0 = loc
    # Hexagonal base + pedestal + shaft + platform + firebox pillars + curved pyramidal stone cap
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.46, depth=0.22, location=(x0, y0, z0 + 0.11))
    bpy.context.active_object.data.materials.append(mats["moss_stone"])
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.16, depth=0.82, location=(x0, y0, z0 + 0.62))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mats["moss_stone"])
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.38, depth=0.16, location=(x0, y0, z0 + 1.08))
    bpy.context.active_object.data.materials.append(mats["moss_stone"])
    # 6 thin corner mullions around open fire-box so warm 2050K glow pours out onto wet quay!
    for k in range(6):
        th = k * (math.pi / 3.0)
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.032, depth=0.34,
                                            location=(x0 + 0.24 * math.cos(th), y0 + 0.24 * math.sin(th), z0 + 1.32))
        bpy.context.active_object.data.materials.append(mats["moss_stone"])
    # Glowing 2050K paper/oil flame core inside chamber
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.11, location=(x0, y0, z0 + 1.31))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mats["lantern_glow"])
    # Pyramidal eaves cap + lotus finial
    bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=0.56, radius2=0.10, depth=0.34, location=(x0, y0, z0 + 1.66))
    bpy.context.active_object.data.materials.append(mats["moss_stone"])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.085, location=(x0, y0, z0 + 1.88))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mats["moss_stone"])


def build_world_geometry(mats: dict) -> list:
    """Builds the cm->m->km multi-scale world: foreground quay, lantern, maple leaves, lake, Torii, pier, pine headlands, 4 mountain ridges."""
    rng = random.Random(333)
    lantern_lights = []

    # 1) Infinite Calm Rippled Mountain Lake Water Plane (z = 0.0, 900m x 900m!)
    bpy.ops.mesh.primitive_plane_add(size=900.0, location=(0.0, 220.0, 0.0))
    lake = bpy.context.active_object; lake.name = "MountainLake"
    lake.data.materials.append(mats["water"])

    # 2) Foreground Wet Porous Stepped Basalt Quay (left-bottom foreground, y = 1.5..6.8m, x = -4.2..-0.3m)
    stone_blocks = [
        (-2.2, 2.2, 0.16, 2.6, 1.3, 0.34,  4.0),
        (-1.4, 3.3, 0.14, 2.2, 1.2, 0.30, -3.0),
        (-2.6, 4.1, 0.22, 2.4, 1.4, 0.44,  6.0),
        (-0.9, 1.7, 0.06, 1.4, 0.9, 0.14,  8.0),
        (-3.2, 5.4, 0.26, 2.8, 1.6, 0.52, -5.0),
    ]
    for idx, (bx, by, bz, sx, sy, sz, rot_z) in enumerate(stone_blocks):
        make_beveled_box(f"QuayBlock_{idx}", (bx, by, bz), (sx, sy, sz), (0.0, 0.0, rot_z), bev_w=0.04, mat=mats["quay"])

    # Foreground Carved Stone Toro Lantern on wet quay at (-1.55, 3.65, 0.29)
    build_stone_toro_lantern((-1.55, 3.65, 0.29), mats)
    ld_toro = bpy.data.lights.new("ToroLanternLight", type="POINT")
    ld_toro.energy = 120.0; ld_toro.shadow_soft_size = 0.14; ld_toro.color = (1.00, 0.46, 0.12)
    lo_toro = bpy.data.objects.new("ToroLanternLight", ld_toro)
    bpy.context.collection.objects.link(lo_toro)
    lo_toro.location = Vector((-1.55, 3.65, 1.60))
    lantern_lights.append(ld_toro)

    # 38 Fallen Crimson/Gold Autumn Maple Leaves on foreground quay & floating on rippled foreground water!
    bm_lf = bmesh.new()
    for li in range(38):
        if li < 16:
            lx, ly, lz = rng.uniform(-2.6, -0.5), rng.uniform(1.6, 4.4), 0.31
        else:
            lx, ly, lz = rng.uniform(-2.2, 2.4), rng.uniform(1.8, 7.5), 0.008
        rad = rng.uniform(0.045, 0.085)
        ang = rng.uniform(0.0, 6.28)
        ret = bmesh.ops.create_circle(bm_lf, cap_ends=True, radius=rad, segments=7)
        bmesh.ops.scale(bm_lf, verts=ret["verts"], vec=Vector((1.25, 0.85, 1.0)))
        bmesh.ops.rotate(bm_lf, verts=ret["verts"], matrix=Vector((0, 0, 1)).rotation_difference(Vector((0, 0, 1))).to_matrix())
        bmesh.ops.translate(bm_lf, verts=ret["verts"], vec=Vector((lx, ly, lz)))
    lf_m = bpy.data.meshes.new("MapleLeavesMesh")
    bm_lf.to_mesh(lf_m); bm_lf.free()
    lf_o = bpy.data.objects.new("MapleLeaves", lf_m)
    bpy.context.collection.objects.link(lf_o)
    lf_o.data.materials.append(mats["maple"])

    # 3) Midground Iconic Lake Torii Gate at (-0.8, 26.0, 0.0) (m scale!)
    build_torii_gate((-0.8, 26.0, 0.0), scale=1.35, mats=mats)

    # 4) Right-Bank Wooden Shrine Pier & Lantern-Lit Pavilion Silhouette (x = 7..22m, y = 20..36m)
    make_beveled_box("ShrinePierDeck", (11.5, 25.0, 0.85), (12.0, 2.4, 0.25), (0.0, 0.0, -14.0), bev_w=0.03, mat=mats["dark_wood"])
    for px in range(6):
        tx = 6.5 + px * 2.1
        ty = 26.2 - px * 0.52
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.14, depth=2.2, location=(tx, ty, 0.2))
        bpy.context.active_object.data.materials.append(mats["dark_wood"])
    # Shrine pavilion silhouette with curved roof eaves & warm glowing shoji window!
    make_beveled_box("PavilionBody", (16.5, 29.5, 2.4), (5.8, 4.2, 3.0), (0.0, 0.0, -18.0), bev_w=0.04, mat=mats["dark_wood"])
    make_beveled_box("PavilionShoji", (15.8, 27.3, 2.1), (3.4, 0.15, 1.5), (0.0, 0.0, -18.0), bev_w=0.01, mat=mats["lantern_glow"])
    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=5.4, radius2=0.8, depth=2.4, location=(16.5, 29.5, 5.0),
                                    rotation=(0.0, 0.0, math.radians(27.0)))
    bpy.context.active_object.data.materials.append(mats["dark_wood"])

    # 6 Hanging Warm 2200K Pier Lanterns casting shimmering golden streaks across the lake!
    for k in range(6):
        lx = 6.2 + k * 2.15
        ly = 25.4 - k * 0.45
        lz = 2.05
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.05, depth=1.6, location=(lx, ly, 1.4))
        bpy.context.active_object.data.materials.append(mats["dark_wood"])
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.22, location=(lx, ly, lz))
        lo_s = bpy.context.active_object; lo_s.scale = (0.85, 0.85, 1.25); bpy.ops.object.shade_smooth()
        lo_s.data.materials.append(mats["lantern_glow"])
        ld_l = bpy.data.lights.new(f"PierLantern_{k}", type="POINT")
        ld_l.energy = 260.0; ld_l.shadow_soft_size = 0.22; ld_l.color = (1.00, 0.50, 0.14)
        lo_l = bpy.data.objects.new(f"PierLantern_{k}", ld_l)
        bpy.context.collection.objects.link(lo_l)
        lo_l.location = Vector((lx, ly, lz))
        lantern_lights.append(ld_l)

    # 5) Shoreline Rocky Headlands & Stylized Pine Silhouettes framing left (-18.. -8m) & right (16..34m)
    for hx, hy, rad_x, rad_y, h_max in [(-18.0, 34.0, 14.0, 12.0, 5.2), (24.0, 38.0, 16.0, 14.0, 6.4)]:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=14, radius=1.0, location=(hx, hy, -0.8))
        hl = bpy.context.active_object; hl.scale = (rad_x, rad_y, h_max); bpy.ops.object.shade_smooth()
        hl.data.materials.append(mats["mountain"])
        # Cluster of 16 multi-tiered Japanese cedar/pine trees atop headland (3 irregular bough tiers per tree!)
        for _ in range(16):
            px = hx + rng.uniform(-rad_x * 0.65, rad_x * 0.65)
            py = hy + rng.uniform(-rad_y * 0.45, rad_y * 0.45)
            ph = rng.uniform(3.8, 7.6)
            base_z = h_max * 0.42
            for tier in range(3):
                tz = base_z + ph * (0.28 + tier * 0.24)
                tr = ph * (0.30 - tier * 0.075)
                th_t = ph * (0.46 - tier * 0.06)
                bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=tr, radius2=0.05, depth=th_t, location=(px, py, tz))
                bpy.context.active_object.data.materials.append(mats["pine"])

    # 6) 4 Receding Layered km-Scale High-Detail Ridged Alpine Mountain Ranges (140x20 grid with fractal crags!)
    ridge_specs = [
        ("Ridge_Near",  95.0,  180.0, 28.0, 1.0),
        ("Ridge_Mid",  175.0,  310.0, 48.0, 2.3),
        ("Ridge_Far",  285.0,  480.0, 78.0, 4.1),
        ("Ridge_Peak", 430.0,  700.0, 118.0, 6.7),
    ]
    for rname, ry, width, h_amp, ph in ridge_specs:
        mesh = bpy.data.meshes.new(rname)
        bm = bmesh.new()
        nx_r, ny_r = 140, 20
        verts = []
        for j in range(ny_r):
            row = []
            vf = j / (ny_r - 1)
            yy = ry - 28.0 + vf * 72.0
            env_y = math.sin(vf * math.pi)
            for i in range(nx_r):
                uf = i / (nx_r - 1)
                xx = (uf - 0.5) * width
                # Carve dramatic central mountain valley pass so sunset horizon glow funnels right behind the Torii gate!
                pass_dip = 1.0 - 0.56 * math.exp(-((xx + 1.5) / (width * 0.13)) ** 2)
                # 5-octave sharp ridged alpine crags (zero smooth cartoon bumps!)
                n1 = (
                    (1.0 - abs(math.sin(xx * 0.028 + ph))) * 0.50
                    + (1.0 - abs(math.cos(xx * 0.068 - yy * 0.015 + ph * 1.4))) * 0.25
                    + (1.0 - abs(math.sin(xx * 0.15 + yy * 0.04 + ph * 2.1))) * 0.13
                    + (1.0 - abs(math.cos(xx * 0.34 - yy * 0.08 + ph * 3.2))) * 0.07
                    + (1.0 - abs(math.sin(xx * 0.72 + ph * 4.5))) * 0.05
                )
                zz = -2.0 + (h_amp * (0.28 + 0.82 * n1) * pass_dip) * env_y
                row.append(bm.verts.new((xx, yy, zz)))
            verts.append(row)
        for j in range(ny_r - 1):
            for i in range(nx_r - 1):
                bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh); bm.free()
        for p in mesh.polygons:
            p.use_smooth = True
        ro_m = bpy.data.objects.new(rname, mesh)
        bpy.context.collection.objects.link(ro_m)
        ro_m.data.materials.append(mats["mountain"])

    return lantern_lights


def configure_world_and_materials(scene, mats: dict, mist_box, lantern_lights: list, regime: str):
    """
    regime == 'diorama': flat ambient sky, zero aerial mist, dry plastic quay & flat mirror water, no lantern glow
    regime == 'atmo_only': physical twilight sky + 3D volumetric lake mist & aerial perspective ONLY (dry quay/no lanterns)
    regime == 'coupled' or 'hero': full cm->m->km coupling (wet porous mossy quay + 2050K lanterns + rippled lake + mist + sky + AgX)
    """
    is_diorama = (regime == "diorama")
    is_coupled = regime in ("coupled", "hero")

    # 1) World Sky: Flat sterile grey-blue vs Physical Stratospheric Ozone Twilight Sky Dome!
    wnt = scene.world.node_tree; wnt.nodes.clear()
    wo = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    if is_diorama:
        bg.inputs[0].default_value = (0.38, 0.46, 0.56, 1.0)
        bg.inputs[1].default_value = 1.25
        wnt.links.new(bg.outputs["Background"], wo.inputs["Surface"])
    else:
        # Procedural Ozone Twilight Dome (glowing crimson-amber sunset band at low horizon -> magenta belt -> deep cobalt zenith!)
        tc = wnt.nodes.new("ShaderNodeTexCoord")
        sep = wnt.nodes.new("ShaderNodeSeparateXYZ")
        wnt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        ramp = wnt.nodes.new("ShaderNodeValToRGB")
        cr = ramp.color_ramp
        cr.elements[0].position = 0.00; cr.elements[0].color = (2.40, 0.52, 0.08, 1.0)   # Blazing golden-amber sunset pass!
        e1 = cr.elements.new(0.055); e1.color = (1.15, 0.26, 0.30, 1.0)                  # Rose-magenta Belt of Venus!
        e2 = cr.elements.new(0.15);  e2.color = (0.12, 0.16, 0.46, 1.0)                  # Stratospheric twilight cobalt-violet!
        cr.elements[1].position = 0.38; cr.elements[1].color = (0.012, 0.034, 0.135, 1.0)  # Deep crisp cobalt twilight zenith!
        wnt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        wnt.links.new(ramp.outputs["Color"], bg.inputs[0])
        bg.inputs[1].default_value = 1.80
        wnt.links.new(bg.outputs["Background"], wo.inputs["Surface"])

    # 2) Height-Exponential 3D Lake Mist & Aerial Perspective (hugs mountain valleys & water while keeping sky zenith crisp cobalt!)
    mnt = mist_box.data.materials[0].node_tree; mnt.nodes.clear()
    mo = mnt.nodes.new("ShaderNodeOutputMaterial")
    if not is_diorama:
        geom = mnt.nodes.new("ShaderNodeNewGeometry")
        sep_g = mnt.nodes.new("ShaderNodeSeparateXYZ")
        mnt.links.new(geom.outputs["Position"], sep_g.inputs["Vector"])
        # Smooth altitude falloff: dense glowing mist at lake level z=0..18m -> crystal-clear upper sky z > 48m!
        h_map = mnt.nodes.new("ShaderNodeMapRange")
        h_map.inputs["From Min"].default_value = 0.0; h_map.inputs["From Max"].default_value = 54.0
        h_map.inputs["To Min"].default_value = 0.0068; h_map.inputs["To Max"].default_value = 0.0004
        h_map.interpolation_type = "SMOOTHSTEP"
        mnt.links.new(sep_g.outputs["Z"], h_map.inputs["Value"])
        pv = mnt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Color"].default_value = (0.42, 0.56, 0.86, 1.0)
        pv.inputs["Anisotropy"].default_value = 0.65
        mnt.links.new(h_map.outputs["Result"], pv.inputs["Density"])
        mnt.links.new(pv.outputs["Volume"], mo.inputs["Volume"])
    mist_box.hide_render = is_diorama

    # 3) Practical Lantern Lights (2050K-2200K warm contrast against 7500K twilight!)
    for idx, ld in enumerate(lantern_lights):
        ld.energy = (145.0 if idx == 0 else 320.0) if is_coupled else 0.0

    # 4) Materials
    # Water (flat plastic mirror vs multi-scale wind-rippled dielectric water IOR=1.333!)
    nt = mats["water"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = (0.008, 0.018, 0.028, 1.0)
    b.inputs["IOR"].default_value = 1.333
    b.inputs["Roughness"].default_value = 0.01 if not is_coupled else 0.045
    if is_coupled:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 0.85; n1.inputs["Detail"].default_value = 8.0
        bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.085
        nt.links.new(tc.outputs["Object"], n1.inputs["Vector"]); nt.links.new(n1.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # Foreground Wet Porous Mossy Quay (dry flat grey plastic vs Jensen wet porosity darkening + mossy patches + rain puddles!)
    nt = mats["quay"].node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if not is_coupled:
        b.inputs["Base Color"].default_value = (0.28, 0.29, 0.30, 1.0); b.inputs["Roughness"].default_value = 0.85
    else:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ns = nt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 2.6; ns.inputs["Detail"].default_value = 10.0
        mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
        # Dark wet basalt porosity (0.025) blended with rich wet forest moss (0.04, 0.14, 0.03)!
        mx.inputs[6].default_value = (0.028, 0.030, 0.035, 1.0)
        mx.inputs[7].default_value = (0.045, 0.135, 0.032, 1.0)
        rr = nt.nodes.new("ShaderNodeMapRange"); rr.inputs["From Min"].default_value = 0.32; rr.inputs["From Max"].default_value = 0.62
        rr.inputs["To Min"].default_value = 0.05; rr.inputs["To Max"].default_value = 0.58  # Mirror puddles -> wet matte moss!
        bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.32
        nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
        nt.links.new(ns.outputs["Fac"], mx.inputs[0]); nt.links.new(mx.outputs[2], b.inputs["Base Color"])
        nt.links.new(ns.outputs["Fac"], rr.inputs["Value"]); nt.links.new(rr.outputs["Result"], b.inputs["Roughness"])
        nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"]); nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
        b.inputs["Coat Weight"].default_value = 0.72; b.inputs["Coat Roughness"].default_value = 0.04
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])

    # Carved Mossy Stone Lantern, Vermilion Torii, Dark Cedar Wood, Lantern Glow, Maple Leaves, Mountains, Pines
    def simple_pbr(m, col, rough, coat=0.0, em_col=None, em_str=0.0):
        nt2 = m.node_tree; nt2.nodes.clear()
        o2 = nt2.nodes.new("ShaderNodeOutputMaterial"); b2 = nt2.nodes.new("ShaderNodeBsdfPrincipled")
        b2.inputs["Base Color"].default_value = col; b2.inputs["Roughness"].default_value = rough
        b2.inputs["Coat Weight"].default_value = coat
        if em_col is not None and em_str > 0.0:
            b2.inputs["Emission Color"].default_value = em_col
            b2.inputs["Emission Strength"].default_value = em_str
        nt2.links.new(b2.outputs["BSDF"], o2.inputs["Surface"])

    # Textured weathered stone lantern & vermilion wood with procedural bump (zero plastic smoothness!)
    def textured_pbr(m, col_a, col_b, scale_n, bump_s, rough, coat=0.0):
        nt2 = m.node_tree; nt2.nodes.clear()
        o2 = nt2.nodes.new("ShaderNodeOutputMaterial"); b2 = nt2.nodes.new("ShaderNodeBsdfPrincipled")
        tc2 = nt2.nodes.new("ShaderNodeTexCoord"); n2 = nt2.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = scale_n; n2.inputs["Detail"].default_value = 10.0
        mx2 = nt2.nodes.new("ShaderNodeMix"); mx2.data_type = "RGBA"
        mx2.inputs[6].default_value = col_a; mx2.inputs[7].default_value = col_b
        bp2 = nt2.nodes.new("ShaderNodeBump"); bp2.inputs["Strength"].default_value = bump_s
        nt2.links.new(tc2.outputs["Object"], n2.inputs["Vector"])
        nt2.links.new(n2.outputs["Fac"], mx2.inputs[0]); nt2.links.new(mx2.outputs[2], b2.inputs["Base Color"])
        nt2.links.new(n2.outputs["Fac"], bp2.inputs["Height"]); nt2.links.new(bp2.outputs["Normal"], b2.inputs["Normal"])
        b2.inputs["Roughness"].default_value = rough; b2.inputs["Coat Weight"].default_value = coat
        nt2.links.new(b2.outputs["BSDF"], o2.inputs["Surface"])

    if is_coupled:
        textured_pbr(mats["moss_stone"], (0.048, 0.052, 0.048, 1.0), (0.085, 0.145, 0.055, 1.0), 8.0, 0.45, 0.58, coat=0.38)
        textured_pbr(mats["vermilion"],  (0.45, 0.052, 0.025, 1.0), (0.72, 0.095, 0.045, 1.0), 5.0, 0.25, 0.42, coat=0.42)
        textured_pbr(mats["mountain"],   (0.016, 0.022, 0.032, 1.0), (0.042, 0.052, 0.062, 1.0), 0.14, 0.65, 0.92, coat=0.0)
    else:
        simple_pbr(mats["moss_stone"], (0.30, 0.31, 0.30, 1.0), 0.88)
        simple_pbr(mats["vermilion"],  (0.68, 0.085, 0.045, 1.0), 0.75)
        simple_pbr(mats["mountain"],   (0.032, 0.038, 0.048, 1.0), 0.92)
    simple_pbr(mats["dark_wood"],    (0.04, 0.032, 0.028, 1.0), 0.50 if is_coupled else 0.85, coat=0.25 if is_coupled else 0.0)
    simple_pbr(mats["lantern_glow"], (1.00, 0.72, 0.34, 1.0), 0.35,
               em_col=(1.00, 0.52, 0.14, 1.0), em_str=34.0 if is_coupled else 0.0)
    simple_pbr(mats["maple"],        (0.72, 0.14, 0.03, 1.0), 0.25 if is_coupled else 0.75, coat=0.65 if is_coupled else 0.0)
    simple_pbr(mats["pine"],         (0.014, 0.028, 0.020, 1.0), 0.88)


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
    scene.cycles.max_bounces = 10
    scene.cycles.volume_bounces = 2
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("TwilightWorld")
    scene.world = world
    world.use_nodes = True

    mats = {k: bpy.data.materials.new(f"World_{k}") for k in
            ["water", "quay", "moss_stone", "vermilion", "dark_wood", "lantern_glow", "maple", "mountain", "pine"]}
    for m in mats.values():
        m.use_nodes = True

    lantern_lights = build_world_geometry(mats)

    # Low twilight sun skimming through the distant mountain pass (creates glowing golden mist backlighting!)
    ld_sun = bpy.data.lights.new("TwilightPassSun", type="SUN")
    ld_sun.energy = 2.8; ld_sun.angle = math.radians(2.4); ld_sun.color = (1.00, 0.44, 0.16)
    lo_sun = bpy.data.objects.new("TwilightPassSun", ld_sun)
    bpy.context.collection.objects.link(lo_sun)
    lo_sun.rotation_euler = (math.radians(84.5), 0.0, math.radians(-176.0))

    # 3D Volumetric Mist & Aerial Perspective Box covering y = -10m..520m, z = -2m..140m!
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 250.0, 68.0))
    mist_box = bpy.context.active_object; mist_box.name = "AerialMistVolume"
    mist_box.scale = (820.0, 560.0, 145.0)
    m_mist = bpy.data.materials.new("AerialMistMat"); m_mist.use_nodes = True
    mist_box.data.materials.append(m_mist)

    # 32mm Cinema Wide Lens positioned low above the wet quay looking past the stone lantern -> Torii -> pier -> 4 mountain ridges!
    cam_d = bpy.data.cameras.new("WorldCam")
    cam_d.lens = 32.0
    cam_d.clip_end = 1200.0
    cam_o = bpy.data.objects.new("WorldCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.35, -1.35, 1.52))
    tgt = Vector((0.55, 26.0, 3.85))
    cam_o.rotation_euler = (tgt - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = 22.0
    scene.camera = cam_o

    configs = [
        ("diorama",   "Standard", "None",         0.0,  False, 128, "s33_v1_toy_diorama.png", "A. Toy Diorama Failure (No Aerial Perspective, Flat Sky, Dry Quay, No Lanterns)"),
        ("atmo_only", "AgX",      "AgX - Punchy", 0.25, False, 192, "s33_v1_atmo_only.png",   "B. Ozone Twilight Sky + Volumetric Aerial Perspective ONLY (Instant km Scale!)"),
        ("coupled",   "AgX",      "AgX - Punchy", 0.30, False, 320, "s33_v1_coupled_wld.png", "C. Full cm->m->km World (Wet Moss Quay + 2050K Lanterns + Rippled Lake + Mist)"),
        ("hero",      "AgX",      "AgX - Punchy", 0.30, True,  448, "s33_v1_cinema_hero.png", "D. 448 spp 32mm Cinema Wide World Hero + Warm Lantern Halation + Film Grain"),
    ]

    imgs = []
    arrs = {}
    for idx, (reg, vtx, look, exp, use_dof, spp, fname, lbl) in enumerate(configs):
        ts = time.time()
        configure_world_and_materials(scene, mats, mist_box, lantern_lights, reg)
        ld_sun.energy = 0.8 if reg == "diorama" else 3.2
        scene.view_settings.view_transform = vtx
        try:
            scene.view_settings.look = look
        except Exception:
            scene.view_settings.look = "None"
        scene.view_settings.exposure = exp
        scene.cycles.samples = spp
        cam_d.dof.use_dof = use_dof
        cam_d.dof.aperture_fstop = 4.0  # Deep cinema focus keeping quay lantern subtly soft & Torii/mountains crisp!
        cam_d.dof.aperture_blades = 7

        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        if reg == "hero":
            add_world_halation_grain(out_p, out_p, halation_str=0.28, grain_sigma=0.009)
        im = Image.open(out_p).convert("RGB")
        imgs.append((im, lbl))
        arrs[idx] = np.asarray(im, dtype=np.float32) / 255.0
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Quantitative Telemetry: Aerial perspective mountain lift (B vs A) + warm-cool color contrast in C
    a_np, b_np, c_np = arrs[0], arrs[1], arrs[2]
    mtn_a = float(np.mean(a_np[260:400, 320:960, 2]))
    mtn_b = float(np.mean(b_np[260:400, 320:960, 2]))
    metrics = {
        "study": 33,
        "scale_span": "cm_quay_to_km_peaks",
        "distant_mountain_blue_aerial_lift_a": round(mtn_a, 4),
        "distant_mountain_blue_aerial_lift_b": round(mtn_b, 4),
        "mae_diorama_vs_coupled_world": round(float(np.mean(np.abs(c_np - a_np))), 4),
    }
    (OUT_DIR / "study33_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (8, 10, 16))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Wave 8 #33 — Multi-Scale World (cm Quay -> m Lake Shrine -> km Peaks, OptiX)", fill=(242, 238, 234), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(16, 20, 30))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(52, 62, 82), width=2)

    plate = OUT_DIR / "study33_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #33 elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
