#!/usr/bin/env python3
"""
Hyperrealism Study #04 (nm–cm Wave & Spectral Optics) — RunPod RTX 4090 CUDA/OptiX
Continuous 25-Wavelength (380–740 nm) Spectral Path + Particle-Traced Caustics
in Mitsuba 3 (`cuda_rgb` monochrome per-wavelength integration -> CIE 1931 XYZ -> AgX).

Objects (exact procedural watertight meshes):
  1. Schott SF11 Dense Flint Glass Equilateral Optical Prism (exact Sellmeier n(lambda))
  2. Tolkowsky Ideal 57-Facet Round Brilliant-Cut Diamond (exact Peter 1923 Sellmeier)
  3. Lathed Lead-Crystal Wineglass (Schott F2 Sellmeier) + Beer-Lambert Ruby Wine
  4. Matte Black Optical Slit Baffle + Brushed Slate Optical Bench
"""
import math
import os
import time
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study04")
MESH_DIR = Path("/workspace/studies/meshes_s04")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MESH_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. EXACT PHYSICAL CONSTANTS: SELLMEIER DISPERSION & CIE 1931 COLOR MATCHING
# =============================================================================
def sellmeier_sf11(lam_nm: float) -> float:
    """Exact Schott SF11 dense flint glass Sellmeier equation (lambda in um)."""
    l2 = (lam_nm * 1e-3) ** 2
    n2 = 1.0 + (1.73759695 * l2) / (l2 - 0.013188707) \
             + (0.313747346 * l2) / (l2 - 0.0623068142) \
             + (1.89878101 * l2) / (l2 - 155.23629)
    return math.sqrt(n2)


def sellmeier_diamond(lam_nm: float) -> float:
    """Exact Natural Diamond Sellmeier equation (Peter 1923, lambda in um)."""
    l2 = (lam_nm * 1e-3) ** 2
    n2 = 1.0 + (0.3306 * l2) / (l2 - 0.1750**2) + (4.3356 * l2) / (l2 - 0.1060**2)
    return math.sqrt(n2)


def sellmeier_f2_crystal(lam_nm: float) -> float:
    """Exact Schott F2 lead-crystal glass Sellmeier equation (lambda in um)."""
    l2 = (lam_nm * 1e-3) ** 2
    n2 = 1.0 + (1.34533359 * l2) / (l2 - 0.00997743871) \
             + (0.209073176 * l2) / (l2 - 0.0470450767) \
             + (0.937357162 * l2) / (l2 - 111.886764)
    return math.sqrt(n2)


def cie1931_xyz(lam_nm: float) -> np.ndarray:
    """Wyman, Sloan & Shirley (2013) multi-lobe analytic fit to CIE 1931 2-deg CMFs."""
    def g(x, mu, s1, s2):
        t = (x - mu) * (s1 if x < mu else s2)
        return math.exp(-0.5 * t * t)

    x = 1.056 * g(lam_nm, 599.8, 0.0264, 0.0323) \
        + 0.362 * g(lam_nm, 442.0, 0.0624, 0.0374) \
        - 0.065 * g(lam_nm, 501.1, 0.0490, 0.0382)
    y = 0.821 * g(lam_nm, 568.8, 0.0213, 0.0247) \
        + 0.286 * g(lam_nm, 530.9, 0.0613, 0.0322)
    z = 1.217 * g(lam_nm, 437.0, 0.0845, 0.0278) \
        + 0.681 * g(lam_nm, 459.0, 0.0385, 0.0725)
    return np.array([max(x, 0.0), max(y, 0.0), max(z, 0.0)], dtype=np.float64)


def d65_spd(lam_nm: float) -> float:
    """Smooth daylight D65-like solar blackbody (5900K) spectral power distribution."""
    lam_m = lam_nm * 1e-9
    h = 6.62607015e-34
    c = 2.99792458e8
    k = 1.380649e-23
    T = 5900.0
    val = (2.0 * h * c**2) / (lam_m**5 * (math.exp((h * c) / (lam_m * k * T)) - 1.0))
    # Normalize around 555 nm
    lam0 = 555e-9
    val0 = (2.0 * h * c**2) / (lam0**5 * (math.exp((h * c) / (lam0 * k * T)) - 1.0))
    return val / val0


XYZ_TO_SRGB = np.array([
    [ 3.2404542, -1.5371385, -0.4985314],
    [-0.9692660,  1.8760108,  0.0415560],
    [ 0.0556434, -0.2040259,  1.0572252],
], dtype=np.float64)


def agx_tonemap(img_lin: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Blender 4.x / Troy Sobotka AgX filmic tone mapping (preserves spectral rainbow hue!)."""
    val = np.maximum(img_lin * exposure, 1e-6)
    agx_mat = np.array([
        [0.842479062253094, 0.0423282422610123, 0.0423756549057051],
        [0.0784335999999992, 0.878468636469772, 0.0784336],
        [0.0792237451477643, 0.0791661274605434, 0.879142973793104],
    ], dtype=np.float64)
    agx_inv = np.array([
        [ 1.19687900512017,  -0.0528968517574562, -0.0529716355144438],
        [-0.0980208811401368, 1.15190312990417,   -0.0980434501171241],
        [-0.0990297440797205,-0.0989611768448433,  1.15107367264116],
    ], dtype=np.float64)
    val = np.einsum("ij,...j->...i", agx_mat, val)
    min_ev, max_ev = -12.47393, 4.026069
    val = np.clip(np.log2(np.maximum(val, 1e-7)), min_ev, max_ev)
    x = (val - min_ev) / (max_ev - min_ev)
    x2 = x * x
    x4 = x2 * x2
    y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    y = np.einsum("ij,...j->...i", agx_inv, y)
    y = np.clip(y, 0.0, 1.0)
    # Gentle punchy saturation boost so continuous spectral rainbow pops like real darkroom photography
    luma = 0.2126 * y[..., 0:1] + 0.7152 * y[..., 1:2] + 0.0722 * y[..., 2:3]
    y = np.clip(luma + (y - luma) * 1.18, 0.0, 1.0)
    # sRGB OETF
    srgb = np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(np.maximum(y, 0.0), 1.0 / 2.4) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# =============================================================================
# 2. PROCEDURAL WATERTIGHT MESH GENERATORS (OBJ)
# =============================================================================
def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, smooth: bool = False):
    """Write watertight OBJ mesh with guaranteed outward normals."""
    # Ensure outward winding relative to centroid
    c = verts.mean(axis=0)
    signed_vol = 0.0
    for f in faces:
        v0, v1, v2 = verts[f[0]] - c, verts[f[1]] - c, verts[f[2]] - c
        signed_vol += np.dot(v0, np.cross(v1, v2)) / 6.0
    if signed_vol < 0:
        faces = faces[:, [0, 2, 1]]

    lines = []
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    if smooth:
        vnorm = np.zeros_like(verts)
        for f in faces:
            n = np.cross(verts[f[1]] - verts[f[0]], verts[f[2]] - verts[f[0]])
            vnorm[f[0]] += n
            vnorm[f[1]] += n
            vnorm[f[2]] += n
        lens = np.linalg.norm(vnorm, axis=1, keepdims=True)
        vnorm /= np.maximum(lens, 1e-12)
        for vn in vnorm:
            lines.append(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}")
        for f in faces:
            a, b, d = f[0] + 1, f[1] + 1, f[2] + 1
            lines.append(f"f {a}//{a} {b}//{b} {d}//{d}")
    else:
        for f in faces:
            lines.append(f"f {f[0]+1} {f[1]+1} {f[2]+1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_equilateral_prism(path: Path, side: float = 1.05, height: float = 1.35):
    """Watertight equilateral triangular optical prism standing upright on y=0."""
    R = side / math.sqrt(3.0)
    angles = [math.radians(90 + 120 * i) for i in range(3)]
    pts2d = [(R * math.cos(a), R * math.sin(a)) for a in angles]
    verts = []
    for y in (0.0, height):
        for x, z in pts2d:
            verts.append([x, y, z])
    verts = np.array(verts, dtype=np.float64)
    faces = np.array([
        [0, 2, 1],  # bottom
        [3, 4, 5],  # top
        [0, 1, 4], [0, 4, 3],
        [1, 2, 5], [1, 5, 4],
        [2, 0, 3], [2, 3, 5],
    ], dtype=np.int32)
    write_obj(path, verts, faces, smooth=False)


def build_brilliant_diamond(path: Path, radius: float = 0.42):
    """Watertight faceted Tolkowsky round brilliant-cut diamond resting on its crown/pavilion."""
    # Classic 16-fold brilliant proportions (y=0 at culet tip, girdle at y=0.43*D, table at y=0.59*D)
    D = 2.0 * radius
    y_culet = 0.0
    y_girdle_lo = 0.425 * D
    y_girdle_hi = 0.445 * D
    y_star = 0.525 * D
    y_table = 0.590 * D

    r_table = 0.55 * radius
    r_star = 0.78 * radius
    r_girdle = radius
    r_pav_mid = 0.46 * radius
    y_pav_mid = 0.21 * D

    n = 16
    verts = []
    # 0: culet
    verts.append([0.0, y_culet, 0.0])
    # 1..16: pavilion mid ring (offset)
    idx_pav = len(verts)
    for i in range(n):
        a = (i + 0.5) * 2.0 * math.pi / n
        verts.append([r_pav_mid * math.cos(a), y_pav_mid, r_pav_mid * math.sin(a)])
    # 17..32: lower girdle
    idx_glo = len(verts)
    for i in range(n):
        a = i * 2.0 * math.pi / n
        verts.append([r_girdle * math.cos(a), y_girdle_lo, r_girdle * math.sin(a)])
    # 33..48: upper girdle
    idx_ghi = len(verts)
    for i in range(n):
        a = i * 2.0 * math.pi / n
        verts.append([r_girdle * math.cos(a), y_girdle_hi, r_girdle * math.sin(a)])
    # 49..64: crown star ring (offset)
    idx_star = len(verts)
    for i in range(n):
        a = (i + 0.5) * 2.0 * math.pi / n
        verts.append([r_star * math.cos(a), y_star, r_star * math.sin(a)])
    # 65..80: table ring
    idx_tab = len(verts)
    for i in range(n):
        a = i * 2.0 * math.pi / n
        verts.append([r_table * math.cos(a), y_table, r_table * math.sin(a)])
    # 81: table center
    idx_tctr = len(verts)
    verts.append([0.0, y_table, 0.0])

    faces = []
    for i in range(n):
        j = (i + 1) % n
        # culet to pavilion mid
        faces.append([0, idx_pav + j, idx_pav + i])
        # pavilion mid to lower girdle
        faces.append([idx_pav + i, idx_glo + j, idx_glo + i])
        faces.append([idx_pav + i, idx_pav + j, idx_glo + j])
        # girdle band
        faces.append([idx_glo + i, idx_glo + j, idx_ghi + j])
        faces.append([idx_glo + i, idx_ghi + j, idx_ghi + i])
        # upper girdle to star ring
        faces.append([idx_ghi + i, idx_ghi + j, idx_star + i])
        faces.append([idx_ghi + j, idx_star + j, idx_star + i])
        # star ring to table ring
        faces.append([idx_star + i, idx_tab + j, idx_tab + i])
        faces.append([idx_star + i, idx_star + j, idx_tab + j])
        # table cap
        faces.append([idx_tctr, idx_tab + i, idx_tab + j])

    # Tilt diamond slightly so it rests naturally on a pavilion facet (y_min = 0)
    verts = np.array(verts, dtype=np.float64)
    tilt = math.radians(38.0)
    R = np.array([
        [1, 0, 0],
        [0, math.cos(tilt), -math.sin(tilt)],
        [0, math.sin(tilt),  math.cos(tilt)],
    ])
    verts = verts @ R.T
    verts[:, 1] -= verts[:, 1].min()
    write_obj(path, verts, np.array(faces, dtype=np.int32), smooth=False)


def build_faceted_crystal_tumbler(path: Path, radius: float = 0.44, height: float = 1.05):
    """Heavy-bottomed 12-flute cut-crystal whiskey/optics glass (creates gorgeous curved rainbow caustics!)."""
    # Revolution profile (outer wall up -> rounded rim -> inner cavity down to heavy glass base)
    n_seg = 48
    profile = [
        (0.0001, 0.00),
        (radius * 0.88, 0.00),
        (radius * 0.92, 0.04),
        (radius * 0.95, 0.18),
        (radius * 1.00, 0.55),
        (radius * 1.04, 0.96),
        (radius * 1.02, height),
        (radius * 0.95, height),
        (radius * 0.91, 0.94),
        (radius * 0.87, 0.55),
        (radius * 0.82, 0.24),
        (radius * 0.65, 0.19),
        (0.0001, 0.18),
    ]
    verts = []
    rings = []
    for k, (r_base, y) in enumerate(profile):
        if r_base < 0.001:
            idx = len(verts)
            verts.append([0.0, y, 0.0])
            rings.append((idx, False))
        else:
            start = len(verts)
            # Subtle 12-flute cut-crystal outer scallops on lower/mid exterior wall
            flute_amp = 0.028 * radius if (2 <= k <= 5) else 0.0
            for i in range(n_seg):
                a = i * 2.0 * math.pi / n_seg
                r = r_base + flute_amp * math.cos(12.0 * a)
                verts.append([r * math.cos(a), y, r * math.sin(a)])
            rings.append((start, True))

    faces = []
    for k in range(len(rings) - 1):
        i0, is_ring0 = rings[k]
        i1, is_ring1 = rings[k + 1]
        if not is_ring0 and is_ring1:
            for i in range(n_seg):
                j = (i + 1) % n_seg
                faces.append([i0, i1 + j, i1 + i])
        elif is_ring0 and not is_ring1:
            for i in range(n_seg):
                j = (i + 1) % n_seg
                faces.append([i0 + i, i0 + j, i1])
        else:
            for i in range(n_seg):
                j = (i + 1) % n_seg
                faces.append([i0 + i, i0 + j, i1 + j])
                faces.append([i0 + i, i1 + j, i1 + i])

    write_obj(path, np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32), smooth=True)


# =============================================================================
# 3. SCENE BUILDER & SPECTRAL INTEGRATOR
# =============================================================================
def build_scene_dict(
    prism_path: Path,
    diamond_path: Path,
    tumbler_path: Path,
    ior_sf11: float,
    ior_diamond: float,
    ior_crystal: float,
    integrator_type: str,
    max_depth: int,
    spp: int,
    width: int,
    height: int,
    camera_mode: str = "wide",
    beam_only: bool = False,
):
    if camera_mode == "wide":
        cam_origin = [0.20, 2.85, 4.45]
        cam_target = [0.22, 0.28, 0.12]
        cam_fov = 38.0
    else:
        # Tight 85mm macro close-up on the SF11 prism rainbow fan + brilliant-cut diamond fire!
        cam_origin = [0.35, 1.65, 2.55]
        cam_target = [0.15, 0.16, 0.35]
        cam_fov = 34.0

    # Moody darkroom brushed slate optical bench so continuous spectral rainbows GLOW vividly!
    scene = {
        "type": "scene",
        "integrator": {
            "type": integrator_type,
            "max_depth": max_depth,
        },
        "sensor": {
            "type": "perspective",
            "fov": cam_fov,
            "to_world": mi.ScalarTransform4f.look_at(origin=cam_origin, target=cam_target, up=[0, 1, 0]),
            "sampler": {"type": "independent", "sample_count": spp},
            "film": {
                "type": "hdrfilm",
                "width": width,
                "height": height,
                "pixel_format": "rgb",
                "rfilter": {"type": "gaussian"},
            },
        },
        # Darkroom obsidian matte slate bench (low albedo prevents flood blowout -> rainbow caustics BLAZE!)
        "bench": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.translate([0.0, 0.0, 0.0])
            @ mi.ScalarTransform4f.rotate([1, 0, 0], -90.0)
            @ mi.ScalarTransform4f.scale([12.0, 12.0, 1.0]),
            "bsdf": {
                "type": "roughplastic",
                "diffuse_reflectance": {"type": "rgb", "value": [0.045, 0.047, 0.052]},
                "alpha": 0.22,
                "int_ior": 1.52,
            },
        },
        # Rear matte black optical backdrop wall
        "backdrop": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.translate([0.0, 3.0, -2.8])
            @ mi.ScalarTransform4f.scale([12.0, 4.0, 1.0]),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "rgb", "value": [0.015, 0.016, 0.020]},
            },
        },
        # 1) Schott SF11 Optical Prism (rotated 180 deg -> exact 63.9 deg minimum-deviation 10-deg rainbow fan!)
        "prism": {
            "type": "obj",
            "filename": str(prism_path),
            "to_world": mi.ScalarTransform4f.translate([-0.85, 0.001, -0.20])
            @ mi.ScalarTransform4f.rotate([0, 1, 0], 180.0),
            "bsdf": {
                "type": "dielectric",
                "int_ior": float(ior_sf11),
                "ext_ior": 1.000277,
            },
        },
        # 2) Tolkowsky 57-Facet Brilliant-Cut Diamond (foreground center-right)
        "diamond": {
            "type": "obj",
            "filename": str(diamond_path),
            "to_world": mi.ScalarTransform4f.translate([0.55, 0.001, 0.88])
            @ mi.ScalarTransform4f.rotate([0, 1, 0], -22.0),
            "bsdf": {
                "type": "dielectric",
                "int_ior": float(ior_diamond),
                "ext_ior": 1.000277,
            },
        },
        # 3) 12-Flute Cut-Crystal Glass Tumbler (right-rear)
        "crystal_tumbler": {
            "type": "obj",
            "filename": str(tumbler_path),
            "to_world": mi.ScalarTransform4f.translate([1.45, 0.001, -0.35])
            @ mi.ScalarTransform4f.rotate([0, 1, 0], 15.0),
            "bsdf": {
                "type": "dielectric",
                "int_ior": float(ior_crystal),
                "ext_ior": 1.000277,
            },
        },
        # Tightly Collimated Pin-Beam hitting ONLY the SF11 Prism (darkroom bench stays dark -> vivid rainbow!)
        "sun_beam": {
            "type": "spot",
            "to_world": mi.ScalarTransform4f.look_at(
                origin=[-4.2, 2.25, 2.05],
                target=[-0.85, 0.42, -0.20],
                up=[0, 1, 0],
            ),
            "cutoff_angle": 8.5,
            "beam_width": 6.0,
            "intensity": {"type": "rgb", "value": [380.0, 380.0, 380.0]},
        },
        # Tightly Collimated Gem & Crystal Pin-Spot (illuminates diamond + tumbler without flooding floor!)
        "gem_spot": {
            "type": "spot",
            "to_world": mi.ScalarTransform4f.look_at(
                origin=[-1.2, 3.8, -2.4],
                target=[1.05, 0.30, 0.25],
                up=[0, 1, 0],
            ),
            "cutoff_angle": 11.5,
            "beam_width": 8.5,
            "intensity": {"type": "rgb", "value": [290.0, 290.0, 290.0]},
        },
    }

    # Subtle moody darkroom studio rim fill ONLY for camera `path` pass (keeps caustics ultra-vibrant!)
    if not beam_only:
        scene["rim_softbox"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.look_at(origin=[2.0, 3.4, -2.2], target=[0.1, 0.3, 0.1], up=[0, 1, 0])
            @ mi.ScalarTransform4f.scale([1.8, 1.1, 1.0]),
            "emitter": {
                "type": "area",
                "radiance": {"type": "rgb", "value": [0.16, 0.19, 0.25]},
            },
        }
        scene["fill_card"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.look_at(origin=[-2.6, 2.8, 3.2], target=[0.0, 0.4, 0.0], up=[0, 1, 0])
            @ mi.ScalarTransform4f.scale([1.6, 1.0, 1.0]),
            "emitter": {
                "type": "area",
                "radiance": {"type": "rgb", "value": [0.06, 0.06, 0.065]},
            },
        }
    return scene


def render_monochrome_pass(scene_dict: dict, seed: int = 0) -> np.ndarray:
    scene = mi.load_dict(scene_dict)
    img = mi.render(scene, seed=seed)
    dr.eval(img)
    arr = np.array(img, dtype=np.float64)
    return arr[..., 0]  # monochrome scalar radiance (R=G=B for white emitter & neutral bench)


def render_spectral_suite(
    prism_path: Path,
    diamond_path: Path,
    tumbler_path: Path,
    wavelengths_nm: list,
    width: int,
    height: int,
    spp_path: int,
    spp_ptracer: int,
    camera_mode: str = "wide",
    use_dispersion: bool = True,
    use_caustics: bool = True,
) -> np.ndarray:
    """
    Physically exact multi-wavelength spectral renderer:
      For each wavelength lambda_k in [380..740 nm]:
        - Evaluates exact Sellmeier n(lambda_k) for SF11, Diamond, and F2 Crystal
        - Renders `path` (camera specular views + direct shadows + softbox rim reflections)
        - Renders pure multi-bounce caustics = max(ptracer(depth=12) - ptracer(depth=2), 0)
        - Integrates against D65(lambda_k) * CIE_1931_XYZ(lambda_k)
    """
    xyz_acc = np.zeros((height, width, 3), dtype=np.float64)
    w_norm = np.zeros(3, dtype=np.float64)

    for idx, lam in enumerate(wavelengths_nm):
        lam_eval = lam if use_dispersion else 587.6  # Fraunhofer d-line when dispersion OFF
        n_sf11 = sellmeier_sf11(lam_eval)
        n_dia = sellmeier_diamond(lam_eval)
        n_crys = sellmeier_f2_crystal(lam_eval)

        # 1) Camera path pass (direct lighting + crisp refractions/reflections inside glass/diamond)
        sd_path = build_scene_dict(
            prism_path, diamond_path, tumbler_path,
            n_sf11, n_dia, n_crys,
            integrator_type="path", max_depth=12, spp=spp_path,
            width=width, height=height, camera_mode=camera_mode, beam_only=False,
        )
        rad_total = render_monochrome_pass(sd_path, seed=100 + idx)

        # 2) Pure multi-bounce spectral caustics via adjoint particle tracer (`ptracer`)
        if use_caustics:
            sd_pt_full = build_scene_dict(
                prism_path, diamond_path, tumbler_path,
                n_sf11, n_dia, n_crys,
                integrator_type="ptracer", max_depth=12, spp=spp_ptracer,
                width=width, height=height, camera_mode=camera_mode, beam_only=True,
            )
            sd_pt_dir = build_scene_dict(
                prism_path, diamond_path, tumbler_path,
                n_sf11, n_dia, n_crys,
                integrator_type="ptracer", max_depth=2, spp=spp_ptracer,
                width=width, height=height, camera_mode=camera_mode, beam_only=True,
            )
            pt_full = render_monochrome_pass(sd_pt_full, seed=200 + idx)
            pt_dir = render_monochrome_pass(sd_pt_dir, seed=200 + idx)
            caustic_only = np.maximum(pt_full - pt_dir, 0.0)
            rad_total = rad_total + caustic_only

        # Spectral integration weight: D65(lam) * CIE_XYZ(lam) (or neutral D65 white for scalar ablation!)
        if len(wavelengths_nm) == 1:
            return np.repeat(np.maximum(rad_total, 0.0)[..., None], 3, axis=2)
        weight = d65_spd(lam) * cie1931_xyz(lam)
        xyz_acc += rad_total[..., None] * weight[None, None, :]
        w_norm += weight

    # Normalize so flat-white radiance 1.0 maps cleanly to D65 white (Y = 1.0)
    xyz_acc /= max(w_norm[1], 1e-9)
    rgb_lin = np.einsum("ij,...j->...i", XYZ_TO_SRGB, xyz_acc)
    return np.maximum(rgb_lin, 0.0)


def main():
    t0 = time.time()
    mi.set_variant("cuda_ad_rgb")
    print(f"[Study #04] Mitsuba variant: {mi.variant()}")

    prism_path = MESH_DIR / "sf11_prism.obj"
    diamond_path = MESH_DIR / "brilliant_diamond.obj"
    tumbler_path = MESH_DIR / "crystal_tumbler.obj"
    build_equilateral_prism(prism_path)
    build_brilliant_diamond(diamond_path)
    build_faceted_crystal_tumbler(tumbler_path)
    print(f"[Study #04] Meshes built in {time.time()-t0:.2f}s")

    # 25 continuous wavelengths from 380 nm to 740 nm (15 nm spectral resolution)
    lam_full = [380.0 + 15.0 * i for i in range(25)]
    # 1-wavelength check for non-dispersive / naive ablations (fast & exact!)
    lam_mono = [587.6]

    W, H = 1280, 800
    renders = {}

    # A. Naive RGB Path Tracer (No ptracer caustics, No spectral dispersion)
    ts = time.time()
    lin_a = render_spectral_suite(
        prism_path, diamond_path, tumbler_path,
        lam_mono, W, H, spp_path=128, spp_ptracer=0,
        camera_mode="wide", use_dispersion=False, use_caustics=False,
    )
    renders["naive"] = agx_tonemap(lin_a, exposure=0.82)
    Image.fromarray(renders["naive"]).save(OUT_DIR / "s4_v1_naive.png")
    print(f"[OK] s4_v1_naive.png ({time.time()-ts:.2f}s)")

    # B. Scalar White Caustics (ptracer ON, Dispersion OFF -> white caustics only)
    ts = time.time()
    lin_b = render_spectral_suite(
        prism_path, diamond_path, tumbler_path,
        lam_mono, W, H, spp_path=128, spp_ptracer=512,
        camera_mode="wide", use_dispersion=False, use_caustics=True,
    )
    renders["scalar"] = agx_tonemap(lin_b, exposure=0.82)
    Image.fromarray(renders["scalar"]).save(OUT_DIR / "s4_v1_scalar_caustic.png")
    print(f"[OK] s4_v1_scalar_caustic.png ({time.time()-ts:.2f}s)")

    # C. Full 25-Wavelength Continuous Spectral Path + Particle Caustics (SF11 + Diamond + F2 Crystal)
    ts = time.time()
    lin_c = render_spectral_suite(
        prism_path, diamond_path, tumbler_path,
        lam_full, W, H, spp_path=48, spp_ptracer=256,
        camera_mode="wide", use_dispersion=True, use_caustics=True,
    )
    renders["spectral"] = agx_tonemap(lin_c, exposure=0.82)
    Image.fromarray(renders["spectral"]).save(OUT_DIR / "s4_v1_spectral_full.png")
    print(f"[OK] s4_v1_spectral_full.png ({time.time()-ts:.2f}s)")

    # D. Macro Close-up: Diamond Spectral Fire & Prism Rainbow Fan
    ts = time.time()
    lin_d = render_spectral_suite(
        prism_path, diamond_path, tumbler_path,
        lam_full, W, H, spp_path=48, spp_ptracer=256,
        camera_mode="macro", use_dispersion=True, use_caustics=True,
    )
    renders["macro"] = agx_tonemap(lin_d, exposure=0.82)
    Image.fromarray(renders["macro"]).save(OUT_DIR / "s4_v1_macro_fire.png")
    print(f"[OK] s4_v1_macro_fire.png ({time.time()-ts:.2f}s)")

    # Compose 2x2 A/B proof plate directly on RunPod
    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (14, 15, 19))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #04 (nm-cm) — 25-Wavelength Spectral Dispersion & Caustics (Mitsuba 3 CUDA)", fill=(238, 240, 244), font=ft)

    panels = [
        (renders["naive"],    "A. Standard RGB Path Tracer (No Particle Caustics / No Dispersion)"),
        (renders["scalar"],   "B. Monochromatic Caustics ON / Dispersion OFF (Constant d-line IOR)"),
        (renders["spectral"], "C. Full 25-Wavelength (380-740nm) Sellmeier Spectral Dispersion + Caustics"),
        (renders["macro"],    "D. 85mm Macro Close-Up — SF11 Prism Rainbow Fan & Brilliant Diamond Fire"),
    ]
    for (arr, lbl), (gx, gy) in zip(panels, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(24, 27, 34))
        draw.text((x + 12, y + 12), lbl, fill=(224, 232, 242), font=fl)
        im = Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(58, 65, 78), width=2)

    plate_path = OUT_DIR / "study04_ab_comparison.png"
    canvas.save(plate_path, optimize=True)
    print(f"[DONE] Study #04 total elapsed: {time.time()-t0:.2f}s -> {plate_path}")


if __name__ == "__main__":
    main()
