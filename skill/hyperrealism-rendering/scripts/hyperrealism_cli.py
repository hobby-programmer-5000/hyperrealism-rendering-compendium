#!/usr/bin/env python3
"""
hyperrealism_cli.py — Deterministic physics calculator, engine router, headless WebGL2
D3D11 capturer, and 2x2 A/B plate composer for the `hyperrealism-rendering` skill.

All structured results and images are written to --output; stdout prints concise status lines only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 1. Verified Optical & Physical Constant Tables
# ---------------------------------------------------------------------------

IOR_TABLE: dict[str, dict[str, Any]] = {
    "vacuum": {"ior": 1.0000, "abbe": None, "note": "Reference vacuum"},
    "air_stp": {"ior": 1.000293, "abbe": None, "note": "Dry air at 0 C, 1 atm"},
    "glacial_ice": {"ior": 1.309, "abbe": None, "note": "Warren & Brandt (2008), 589 nm"},
    "water_20c": {"ior": 1.333, "abbe": 55.7, "note": "Pure liquid water, 589 nm"},
    "human_cornea": {"ior": 1.376, "abbe": None, "note": "Gullstrand schematic eye"},
    "soft_tissue": {"ior": 1.395, "abbe": None, "note": "Human skin/soft tissue range 1.38-1.41"},
    "fused_silica": {"ior": 1.458, "abbe": 67.8, "note": "Low-dispersion quartz glass"},
    "crown_glass_bk7": {"ior": 1.5168, "abbe": 64.17, "note": "Schott N-BK7 optical glass"},
    "jadeite": {"ior": 1.660, "abbe": None, "note": "Imperial Burmese jadeite"},
    "flint_glass_sf11": {"ior": 1.7847, "abbe": 25.76, "note": "High-dispersion Schott SF11 prism"},
    "diamond": {"ior": 2.417, "abbe": 55.3, "note": "Natural diamond, strong spectral fire"},
}

# Sellmeier coefficients (B1, B2, B3, C1_um2, C2_um2, C3_um2) for lambda in micrometers
SELLMEIER_TABLE: dict[str, dict[str, Any]] = {
    "N-BK7": {
        "B": [1.03961212, 0.231792344, 1.01046945],
        "C": [0.00600069867, 0.0200179144, 103.560653],
        "range_nm": [300, 2500],
    },
    "SF11": {
        "B": [1.73759695, 0.313747346, 1.89878101],
        "C": [0.013188707, 0.0623068142, 155.23629],
        "range_nm": [370, 2500],
    },
    "water": {
        "B": [0.5684027565, 0.1726177391, 0.02086189578],
        "C": [0.005101829712, 0.01821153936, 0.02620722293],
        "range_nm": [380, 780],
    },
    "diamond": {
        "B": [0.3306, 4.3356, 0.0],
        "C": [0.1750**2, 0.1060**2, 1.0],
        "range_nm": [380, 780],
    },
}

ATMOSPHERE_CONSTANTS: dict[str, Any] = {
    "earth_radius_km": 6371.0,
    "atmosphere_top_km": 100.0,
    "rayleigh_scale_height_km": 8.0,
    "mie_scale_height_km": 1.2,
    "ozone_peak_km": 25.0,
    "ozone_width_km": 15.0,
    "rayleigh_sigma_s_per_m": [5.802e-6, 13.558e-6, 33.1e-6],
    "mie_sigma_s_per_m": [3.996e-6, 3.996e-6, 3.996e-6],
    "mie_g_typical": 0.80,
    "ozone_sigma_a_per_m": [0.650e-6, 1.881e-6, 0.085e-6],
    "aurora_lines_nm": {
        "N2_plus_violet": {"nm": 427.8, "alt_km": "95-115"},
        "OI_emerald_green": {"nm": 557.7, "alt_km": "110-210"},
        "OI_crimson_red": {"nm": 630.0, "alt_km": "200-340"},
    },
}


def eval_sellmeier(material: str, wavelength_nm: float) -> float:
    spec = SELLMEIER_TABLE[material]
    lam_um = wavelength_nm / 1000.0
    l2 = lam_um * lam_um
    n2 = 1.0
    for b, c in zip(spec["B"], spec["C"]):
        if b != 0.0:
            n2 += (b * l2) / (l2 - c)
    return math.sqrt(max(1.0, n2))


def eval_fresnel(n1: float, n2: float, angle_deg: float) -> dict[str, Any]:
    theta_i = math.radians(max(0.0, min(90.0, angle_deg)))
    cos_i = math.cos(theta_i)
    sin_i = math.sin(theta_i)
    f0 = ((n1 - n2) / (n1 + n2)) ** 2
    schlick = f0 + (1.0 - f0) * ((1.0 - cos_i) ** 5)

    sin_t = (n1 / n2) * sin_i
    tir = sin_t >= 1.0
    if tir:
        rs = rp = r_unpol = 1.0
        theta_t_deg = None
    else:
        cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
        rs = ((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)) ** 2
        rp = ((n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)) ** 2
        r_unpol = 0.5 * (rs + rp)
        theta_t_deg = math.degrees(math.asin(sin_t))

    brewster_deg = math.degrees(math.atan2(n2, n1))
    critical_deg = math.degrees(math.asin(n2 / n1)) if n1 > n2 else None
    return {
        "n1": n1,
        "n2": n2,
        "angle_deg": angle_deg,
        "F0": round(f0, 6),
        "schlick_reflectance": round(schlick, 6),
        "exact_Rs": round(rs, 6),
        "exact_Rp": round(rp, 6),
        "exact_unpolarized_R": round(r_unpol, 6),
        "total_internal_reflection": tir,
        "refracted_angle_deg": None if theta_t_deg is None else round(theta_t_deg, 4),
        "brewster_angle_deg": round(brewster_deg, 4),
        "critical_angle_deg": None if critical_deg is None else round(critical_deg, 4),
    }


def _cie_bar_approx(lam_nm: float) -> tuple[float, float, float]:
    """Wyman et al. (2013) analytic multi-lobe fit to CIE 1931 2-deg color matching functions."""
    def g(x: float, mu: float, s1: float, s2: float) -> float:
        t = (x - mu) * (s1 if x < mu else s2)
        return math.exp(-0.5 * t * t)

    x = (
        1.056 * g(lam_nm, 599.8, 1 / 37.9, 1 / 31.0)
        + 0.362 * g(lam_nm, 442.0, 1 / 16.0, 1 / 26.7)
        - 0.065 * g(lam_nm, 501.1, 1 / 20.4, 1 / 26.2)
    )
    y = (
        0.821 * g(lam_nm, 568.8, 1 / 46.9, 1 / 40.5)
        + 0.286 * g(lam_nm, 530.9, 1 / 16.3, 1 / 31.1)
    )
    z = (
        1.217 * g(lam_nm, 437.0, 1 / 11.8, 1 / 36.0)
        + 0.681 * g(lam_nm, 459.0, 1 / 26.0, 1 / 13.8)
    )
    return (x, y, z)


def eval_blackbody(temp_k: float) -> dict[str, Any]:
    """Planckian blackbody chromaticity & normalized linear/sRGB color from 380-780 nm integration."""
    if temp_k <= 0:
        raise ValueError("temp_k must be positive")
    c2 = 1.438776877e-2  # h*c/k_B in m*K
    wien_peak_nm = 2.897771955e6 / temp_k

    X = Y = Z = 0.0
    for nm in range(380, 785, 5):
        lam = nm * 1e-9
        exponent = min(700.0, c2 / (lam * temp_k))
        radiance = (1.0 / (lam**5)) / (math.exp(exponent) - 1.0)
        xb, yb, zb = _cie_bar_approx(float(nm))
        X += radiance * xb
        Y += radiance * yb
        Z += radiance * zb

    # XYZ -> linear sRGB (D65)
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    b = 0.0557 * X - 0.2040 * Y + 1.0570 * Z
    r, g, b = max(0.0, r), max(0.0, g), max(0.0, b)
    m = max(r, g, b, 1e-30)
    lin = [round(r / m, 5), round(g / m, 5), round(b / m, 5)]

    def to_srgb(v: float) -> float:
        return 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055

    srgb = [round(max(0.0, min(1.0, to_srgb(v))), 5) for v in lin]
    hex_code = "#{:02X}{:02X}{:02X}".format(*(int(round(v * 255)) for v in srgb))
    return {
        "temperature_k": temp_k,
        "wien_peak_nm": round(wien_peak_nm, 2),
        "normalized_linear_srgb": lin,
        "normalized_srgb": srgb,
        "hex": hex_code,
    }


def eval_thinfilm(thickness_nm: float, n_film: float, angle_deg: float) -> dict[str, Any]:
    """Air-film-air soap bubble Airy optical path difference and RGB reflectance."""
    sin_i = math.sin(math.radians(angle_deg))
    cos_t = math.sqrt(max(0.0, 1.0 - (sin_i / n_film) ** 2))
    opd_nm = 2.0 * n_film * thickness_nm * cos_t
    f0 = ((1.0 - n_film) / (1.0 + n_film)) ** 2

    X = Y = Z = 0.0
    Yn = 0.0
    for nm in range(380, 785, 5):
        # Half-wave phase shift at front air->film interface -> constructive at opd = (m + 0.5) * lambda
        delta = (2.0 * math.pi * opd_nm) / nm + math.pi
        airy = (4.0 * f0 * (math.sin(delta * 0.5) ** 2)) / (
            (1.0 - f0) ** 2 + 4.0 * f0 * (math.sin(delta * 0.5) ** 2)
        )
        xb, yb, zb = _cie_bar_approx(float(nm))
        X += airy * xb
        Y += airy * yb
        Z += airy * zb
        Yn += yb

    if Yn > 0:
        X /= Yn
        Y /= Yn
        Z /= Yn
    r = max(0.0, 3.2406 * X - 1.5372 * Y - 0.4986 * Z)
    g = max(0.0, -0.9689 * X + 1.8758 * Y + 0.0415 * Z)
    b = max(0.0, 0.0557 * X - 0.2040 * Y + 1.0570 * Z)
    m = max(r, g, b, 1e-6)
    return {
        "thickness_nm": thickness_nm,
        "n_film": n_film,
        "angle_deg": angle_deg,
        "optical_path_diff_nm": round(opd_nm, 2),
        "raw_linear_rgb": [round(r, 5), round(g, 5), round(b, 5)],
        "normalized_hue_rgb": [round(r / m, 5), round(g / m, 5), round(b / m, 5)],
    }


def cmd_physics(args: argparse.Namespace) -> None:
    topic = args.topic
    out: dict[str, Any] = {"topic": topic}

    if topic in ("ior", "all"):
        out["ior_table"] = {
            k: {**v, "F0_in_air": round(((v["ior"] - 1.0) / (v["ior"] + 1.0)) ** 2, 6)}
            for k, v in IOR_TABLE.items()
        }

    if topic in ("sellmeier", "all"):
        lam = args.wavelength_nm
        out["sellmeier"] = {
            "wavelength_nm": lam,
            "materials": {
                m: {
                    "n_at_wavelength": round(eval_sellmeier(m, lam), 6),
                    "n_red_656nm": round(eval_sellmeier(m, 656.3), 6),
                    "n_green_588nm": round(eval_sellmeier(m, 587.6), 6),
                    "n_blue_486nm": round(eval_sellmeier(m, 486.1), 6),
                }
                for m in SELLMEIER_TABLE
            },
        }

    if topic in ("fresnel", "snell", "all"):
        out["fresnel_snell"] = eval_fresnel(args.n1, args.ior, args.angle_deg)
        out["air_in_ice_bubble"] = eval_fresnel(1.309, 1.000293, args.angle_deg)
        out["underwater_snell_window"] = eval_fresnel(1.333, 1.000293, args.angle_deg)

    if topic in ("blackbody", "all"):
        out["blackbody_query"] = eval_blackbody(args.temp_k)
        if topic == "all":
            out["blackbody_presets"] = [eval_blackbody(t) for t in (1100, 1800, 2800, 5500, 6500)]

    if topic in ("thinfilm", "all"):
        out["thinfilm"] = eval_thinfilm(args.thickness_nm, args.ior, args.angle_deg)

    if topic in ("atmosphere", "all"):
        out["atmosphere"] = ATMOSPHERE_CONSTANTS

    if topic in ("sabine", "all"):
        t60 = (0.161 * args.room_volume_m3) / max(1e-6, args.absorption_sabins)
        out["sabine_reverb"] = {
            "formula": "T60 = 0.161 * V / A",
            "volume_m3": args.room_volume_m3,
            "absorption_sabins": args.absorption_sabins,
            "T60_seconds": round(t60, 4),
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Success! Physics data written to: {out_path}")


# ---------------------------------------------------------------------------
# 2. Local Capability Probe & Engine Router
# ---------------------------------------------------------------------------

def probe_local_environment() -> dict[str, Any]:
    chrome_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    chrome_path = next((c for c in chrome_candidates if c and Path(c).exists()), None)
    blender_path = shutil.which("blender")
    nvidia_smi = shutil.which("nvidia-smi")
    gpu_name = None
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                gpu_name = proc.stdout.strip().splitlines()[0]
        except Exception:
            gpu_name = None

    return {
        "chrome_headless": chrome_path,
        "blender": blender_path,
        "nvidia_gpu": gpu_name,
        "python_taichi": importlib.util.find_spec("taichi") is not None,
        "python_mitsuba": importlib.util.find_spec("mitsuba") is not None,
        "python_pillow": importlib.util.find_spec("PIL") is not None,
    }


def cmd_route(args: argparse.Namespace) -> None:
    env = probe_local_environment()
    dom = args.domain.lower()
    scale = args.scale
    rt = args.realtime

    if rt == "yes":
        primary = "WebGL2 / Three.js / WebGPU TSL"
        reason = "User requested real-time interactive rendering."
        needs_remote = False
    elif any(k in dom for k in ("spectral", "prism", "dispersion", "diamond", "caustic")):
        primary = "Mitsuba 3 (cuda_ad_mono 25-wavelength sweep)" if "water" not in dom else "Taichi CUDA Photon Mapping"
        reason = "Spectral dispersion or multi-million photon caustics require wavelength-resolved or CUDA photon transport."
        needs_remote = not (env["nvidia_gpu"] and (env["python_mitsuba"] or env["python_taichi"]))
    elif any(k in dom for k in ("black hole", "geodesic", "aurora", "saturn", "thin-film", "soap bubble", "mpm", "rain", "ripple", "asphalt")):
        primary = "Taichi CUDA (arch=ti.cuda)"
        reason = "Custom GPU PDE/ODE kernels (RK4 geodesics, MLS-MPM, Airy interference, capillary wavefields, orbital raymarching)."
        needs_remote = not (env["nvidia_gpu"] and env["python_taichi"])
    elif any(k in dom for k in ("cloud", "fire", "smoke", "cloth", "velvet", "silk", "leaf", "ice", "jade", "fracture", "metal", "patina", "bevel", "bokeh", "eye", "hair", "sss")):
        primary = "Blender 4.2 Cycles OptiX (OIDN + AgX)"
        reason = "True 3D meshes, Random-Walk SSS, 3D hair, 16-64 bounce volumes, bevel modifiers, and physical camera aperture."
        needs_remote = not (env["nvidia_gpu"] and env["blender"])
    elif scale in ("km", "mm", "cm") and rt == "auto":
        primary = "WebGL2 / Three.js (Interactive) or Blender 4.2 Cycles OptiX (Offline Hero)"
        reason = "Feasible in real-time WebGL2 with D3D11 validation or offline OptiX for reference fidelity."
        needs_remote = False
    else:
        primary = "Blender 4.2 Cycles OptiX"
        reason = "Default physically based path-tracing reference engine."
        needs_remote = not (env["nvidia_gpu"] and env["blender"])

    decision = {
        "query": {"domain": args.domain, "scale": scale, "realtime": rt},
        "local_environment": env,
        "recommended_primary_engine": primary,
        "rationale": reason,
        "local_gpu_stack_missing": needs_remote,
        "action_if_missing": (
            "Ask user to choose between (a) local WebGL2/CPU preview fallback or (b) remote GPU (RunPod). "
            "Never start paid cloud GPUs without explicit confirmation."
            if needs_remote
            else "Ready to execute locally."
        ),
        "required_ab_regimes": [
            "A. Naive/Sterile Baseline (wrong IOR, zero bevels, flat lighting, or pinhole clamp)",
            "B. Isolated Single Physical Mechanism",
            "C. Full Physical Model (AgX filmic tone mapping)",
            "D. Stress View or Contrasting Physical Variant",
        ],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Success! Engine route written to: {out_path}")


# ---------------------------------------------------------------------------
# 3. Headless Chrome D3D11 WebGL2 Capture
# ---------------------------------------------------------------------------

def cmd_capture_web(args: argparse.Namespace) -> None:
    html_path = Path(args.html).resolve()
    if not html_path.exists():
        print(f"Error: HTML file not found: {html_path}", file=sys.stderr)
        sys.exit(1)

    env = probe_local_environment()
    chrome = args.chrome_bin or env["chrome_headless"]
    if not chrome or not Path(chrome).exists():
        print("Error: Chrome executable not found. Pass --chrome-bin explicitly.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = [q.strip() for q in args.queries.split(",") if q.strip()]
    if not queries:
        queries = ["hud=0"]

    results = []
    with tempfile.TemporaryDirectory(prefix="hyperrealism_chrome_", ignore_cleanup_errors=True) as tmp_profile:
        for idx, q in enumerate(queries):
            url = html_path.as_uri() + (f"?{q}" if q else "")
            png_path = out_dir / f"panel_{idx:02d}.png"
            cmd = [
                chrome,
                "--headless=new",
                f"--user-data-dir={tmp_profile}",
                "--no-sandbox",
                "--disable-crash-reporter",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--use-angle=d3d11",
                f"--window-size={args.width},{args.height}",
                f"--screenshot={png_path}",
                url,
            ]
            try:
                # DEVNULL prevents Windows chrome_crashpad_handler pipe inheritance deadlock
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=args.timeout,
                )
                ok = proc.returncode == 0 and png_path.exists() and png_path.stat().st_size > 0
                results.append(
                    {
                        "index": idx,
                        "query": q,
                        "url": url,
                        "png": str(png_path),
                        "bytes": png_path.stat().st_size if png_path.exists() else 0,
                        "ok": ok,
                    }
                )
            except subprocess.TimeoutExpired:
                results.append({"index": idx, "query": q, "url": url, "png": str(png_path), "ok": False, "error": "timeout"})

    report = {
        "html": str(html_path),
        "chrome": chrome,
        "resolution": [args.width, args.height],
        "captured": results,
        "all_ok": all(r.get("ok") for r in results),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not report["all_ok"]:
        print(f"Error: One or more captures failed. See: {out_path}", file=sys.stderr)
        sys.exit(1)
    print(f"Success! Captured {len(results)} panel(s). Report written to: {out_path}")


# ---------------------------------------------------------------------------
# 4. 2x2 Scientific A/B Comparison Plate Composer
# ---------------------------------------------------------------------------

def cmd_compose_plate(args: argparse.Namespace) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Error: Pillow is required. Run with: uv run --with pillow ...", file=sys.stderr)
        sys.exit(1)

    input_paths = [Path(p.strip()) for p in args.inputs.split(",") if p.strip()]
    labels = [l.strip() for l in args.labels.split("|") if l.strip()] if "|" in args.labels else [
        l.strip() for l in args.labels.split(",") if l.strip()
    ]
    if len(input_paths) != 4:
        print(f"Error: Expected exactly 4 input PNG paths, got {len(input_paths)}.", file=sys.stderr)
        sys.exit(1)
    for p in input_paths:
        if not p.exists():
            print(f"Error: Missing input image: {p}", file=sys.stderr)
            sys.exit(1)
    if len(labels) != 4:
        labels = [f"Panel {chr(65 + i)}" for i in range(4)]

    pw, ph, pad, hdr, top = args.panel_width, args.panel_height, 16, 44, 56
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + top), (10, 12, 16))
    draw = ImageDraw.Draw(canvas)

    font_candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    font_path = next((f for f in font_candidates if Path(f).exists()), None)
    if font_path:
        ft = ImageFont.truetype(font_path, 24)
        fl = ImageFont.truetype(font_path, 16)
    else:
        ft = fl = ImageFont.load_default()

    draw.text((pad, 14), args.title, fill=(240, 244, 248), font=ft)

    for (p, lbl), (gx, gy) in zip(zip(input_paths, labels), [(0, 0), (1, 0), (0, 1), (1, 1)]):
        im = Image.open(p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        x = pad + gx * (pw + pad)
        y = top + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(18, 22, 30))
        draw.text((x + 12, y + 12), lbl, fill=(230, 236, 244), font=fl)
        canvas.paste(im, (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(56, 66, 82), width=2)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Success! 2x2 plate written to: {out_path} ({canvas.size[0]}x{canvas.size[1]})")


# ---------------------------------------------------------------------------
# 5. Deterministic Perceptual Aesthetics & Appropriateness Critique Engine
# ---------------------------------------------------------------------------

def cmd_critique(args: argparse.Namespace) -> None:
    """Evaluate luminance squint structure, 70/30 visual rest, salience focus, gamut restraint, and edge balance."""
    try:
        from PIL import Image
    except ImportError:
        print(
            "Error: Pillow is required for `critique`. Run with `uv run --with pillow ...` "
            "or install Pillow (`pip install pillow`).",
            file=sys.stderr,
        )
        sys.exit(1)

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: Image not found: {img_path}", file=sys.stderr)
        sys.exit(1)

    intent = args.intent.lower()
    im = Image.open(img_path).convert("RGB")
    orig_w, orig_h = im.size

    def _pix_list(img_obj: Any) -> list[Any]:
        fn = getattr(img_obj, "get_flattened_data", None)
        return list(fn()) if callable(fn) else list(img_obj.getdata())

    # 1. Squint Test (Livingstone dorsal 'Where' stream & Gurney 3-value grouping): 64x36 grayscale
    sq_w, sq_h = 64, 36
    sq_luma = [v / 255.0 for v in _pix_list(im.resize((sq_w, sq_h), Image.Resampling.BILINEAR).convert("L"))]
    sq_sorted = sorted(sq_luma)
    n_sq = len(sq_sorted)
    p05 = sq_sorted[int(0.05 * (n_sq - 1))]
    p50 = sq_sorted[int(0.50 * (n_sq - 1))]
    p90 = sq_sorted[int(0.90 * (n_sq - 1))]
    p95 = sq_sorted[int(0.95 * (n_sq - 1))]
    p99 = sq_sorted[int(0.99 * (n_sq - 1))]
    mean_luma = sum(sq_luma) / n_sq
    value_range = p95 - p05
    specular_headroom = p99 - p90  # Fleming (2014) statistical highlight cue
    shadow_pct = sum(1 for v in sq_luma if v < 0.25) / n_sq
    mid_pct = sum(1 for v in sq_luma if 0.25 <= v <= 0.75) / n_sq
    high_pct = sum(1 for v in sq_luma if v > 0.75) / n_sq
    clipped_white_pct = sum(1 for v in sq_luma if v >= 0.98) / n_sq

    # 2 & 3 & 5. Working 320x180 luma grid for 70/30 Rest Area Ratio, Focal Salience, and Border vs Interior Edges
    aw, ah = 320, 180
    luma_im = im.resize((aw, ah), Image.Resampling.BILINEAR).convert("L")
    l_pix = [v / 255.0 for v in _pix_list(luma_im)]

    gx_tiles, gy_tiles = 8, 8
    tile_sum = [0.0] * (gx_tiles * gy_tiles)
    tile_cnt = [0] * (gx_tiles * gy_tiles)
    interior_sum, interior_cnt = 0.0, 0
    border_sum, border_cnt = 0.0, 0

    bx0, bx1 = int(aw * 0.12), int(aw * 0.88)
    by0, by1 = int(ah * 0.12), int(ah * 0.88)

    for y in range(ah - 1):
        row_off = y * aw
        next_off = (y + 1) * aw
        ty = min(gy_tiles - 1, (y * gy_tiles) // ah)
        for x in range(aw - 1):
            v00 = l_pix[row_off + x]
            g = abs(l_pix[row_off + x + 1] - v00) + abs(l_pix[next_off + x] - v00)
            tx = min(gx_tiles - 1, (x * gx_tiles) // aw)
            tidx = ty * gx_tiles + tx
            tile_sum[tidx] += g
            tile_cnt[tidx] += 1
            if bx0 <= x < bx1 and by0 <= y < by1:
                interior_sum += g
                interior_cnt += 1
            else:
                border_sum += g
                border_cnt += 1

    tile_means = [tile_sum[i] / max(tile_cnt[i], 1) for i in range(gx_tiles * gy_tiles)]
    mean_grad = sum(tile_means) / len(tile_means)
    sorted_asc = sorted(tile_means)
    med_tile = sorted_asc[len(sorted_asc) // 2]
    p90_tile = sorted_asc[int(0.90 * (len(sorted_asc) - 1))]
    # Scale-invariant Areas of Rest: quiet relative to the frame's own 90th-percentile hero detail peak!
    rest_thresh = max(0.015, p90_tile * 0.42)
    rest_tiles = sum(1 for g in tile_means if g < rest_thresh)
    rest_area_ratio = rest_tiles / len(tile_means)

    sorted_tiles = list(reversed(sorted_asc))
    top_k = max(1, int(round(len(sorted_tiles) * 0.20)))
    total_energy = sum(sorted_tiles) + 1e-9
    top20_energy_share = sum(sorted_tiles[:top_k]) / total_energy
    peak_to_median = p90_tile / max(med_tile, 0.004)

    interior_grad = interior_sum / max(interior_cnt, 1)
    border_grad = border_sum / max(border_cnt, 1)
    border_to_interior_ratio = border_grad / max(interior_grad, 1e-6)

    # 4. Gamut Restraint & Sobotka 'Notorious Six' Neon Clip Audit (320x180 HSV)
    hsv_pix = _pix_list(im.resize((aw, ah), Image.Resampling.BILINEAR).convert("HSV"))
    n_hsv = len(hsv_pix)
    sats = [s / 255.0 for (_, s, _) in hsv_pix]
    sats_sorted = sorted(sats)
    mean_sat = sum(sats) / n_hsv
    p90_sat = sats_sorted[int(0.90 * (n_hsv - 1))]
    high_sat_pct = sum(1 for s in sats if s > 0.65) / n_hsv
    neon_clip_pct = sum(1 for (_, s, v) in hsv_pix if (v / 255.0) > 0.90 and (s / 255.0) > 0.75) / n_hsv

    # Score the 5 calibrated perceptual pillars (total 100 pts)
    pillars: dict[str, dict[str, Any]] = {}
    recommendations: list[str] = []

    # Pillar 1: Squint Value Structure & Fleming Specular Cues (30 pts)
    # Continuous tonal span scoring: 0.22 -> 8 pts, 0.55+ -> 22 pts, plus 8 pts for 3-zone balance & specular cues!
    range_pts = int(round(max(0.0, min(1.0, (value_range - 0.14) / 0.44)) * 22.0))
    balance_pts = 8
    p1_notes: list[str] = []
    if value_range < 0.40:
        p1_notes.append(f"Compressed tonal range (p95-p05={value_range:.2f} < 0.40); deepen shadows or motivate one stronger key light (Deakins/Gurney).")
    if mid_pct > 0.88:
        balance_pts -= 5
        p1_notes.append(f"Muddy midtone trap ({mid_pct*100:.0f}% pixels stuck in 0.25-0.75); add shadow or highlight anchors (Gurney 3-value grouping).")
    if specular_headroom < 0.025 and intent != "moody":
        balance_pts -= 3
        p1_notes.append(f"Weak specular highlight headroom (p99-p90={specular_headroom:.3f}); add motivated directional catchlight for material readability (Fleming 2014).")
    if intent == "moody" and mean_luma > 0.58:
        balance_pts -= 6
        p1_notes.append(f"Moody intent looks over-exposed or double-gamma washed (mean_luma={mean_luma:.2f} > 0.58); check single-pass AgX and cut ambient fill.")
    if clipped_white_pct > 0.06:
        balance_pts -= 5
        p1_notes.append(f"White highlight clipping ({clipped_white_pct*100:.1f}% > 6%); use AgX highlight roll-off.")
    p1_pts = max(0, min(30, range_pts + max(0, balance_pts)))
    pillars["squint_value_structure"] = {
        "score": p1_pts,
        "max_score": 30,
        "status": "PASS" if p1_pts >= 22 else "WARN",
        "metrics": {
            "mean_luma": round(mean_luma, 4),
            "p05": round(p05, 4),
            "p50": round(p50, 4),
            "p95": round(p95, 4),
            "value_range": round(value_range, 4),
            "specular_headroom": round(specular_headroom, 4),
            "shadow_mid_high_pct": [round(shadow_pct, 3), round(mid_pct, 3), round(high_pct, 3)],
            "clipped_white_pct": round(clipped_white_pct, 4),
        },
        "notes": p1_notes,
    }
    recommendations.extend(p1_notes)

    # Pillar 2: 70/30 Scale-Invariant Areas of Rest & Anti-Sterile Articulation (25 pts)
    p2_pts = 25
    p2_notes: list[str] = []
    # Minimalist atmospheric shots with strong value span (>=0.40) and focal peak are NOT sterile; only flag truly lifeless low-contrast frames!
    if p90_tile < 0.016 or (p90_tile < 0.028 and value_range < 0.35):
        p2_pts -= 13
        p2_notes.append(f"Sterile / under-articulated frame (p90_tile_grad={p90_tile:.4f}, val_range={value_range:.2f}); hero lacks readable silhouette or material cues.")
    elif rest_area_ratio < 0.32:
        p2_pts -= 13
        p2_notes.append(f"Low visual rest ({rest_area_ratio*100:.1f}% < 32%, 'CG Soup'); quiet secondary textures/walls to protect 70/30 Areas of Rest.")
    elif rest_area_ratio > 0.94:
        p2_pts -= 10
        p2_notes.append(f"Overly empty frame ({rest_area_ratio*100:.1f}% quiet tiles); strengthen hero focal mass.")
    p2_pts = max(0, p2_pts)
    pillars["visual_rest_70_30"] = {
        "score": p2_pts,
        "max_score": 25,
        "status": "PASS" if p2_pts >= 19 else "WARN",
        "metrics": {
            "rest_area_ratio": round(rest_area_ratio, 4),
            "mean_tile_gradient": round(mean_grad, 5),
            "p90_tile_gradient": round(p90_tile, 5),
        },
        "notes": p2_notes,
    }
    recommendations.extend(p2_notes)

    # Pillar 3: Focal Salience Concentration (20 pts)
    p3_pts = 20
    p3_notes: list[str] = []
    if top20_energy_share < 0.35:
        p3_pts -= 12
        p3_notes.append(f"Diffuse salience (top-20% share={top20_energy_share*100:.1f}% < 35%, peak/med={peak_to_median:.2f}); concentrate contrast on one primary focal point (Itti/Koch, Calahan).")
    pillars["focal_salience_focus"] = {
        "score": p3_pts,
        "max_score": 20,
        "status": "PASS" if p3_pts >= 15 else "WARN",
        "metrics": {
            "top20_energy_share": round(top20_energy_share, 4),
            "peak_to_median_ratio": round(peak_to_median, 3),
        },
        "notes": p3_notes,
    }
    recommendations.extend(p3_notes)

    # Pillar 4: Gamut & Sobotka Notorious-Six Restraint (15 pts)
    p4_pts = 15
    p4_notes: list[str] = []
    if neon_clip_pct > 0.02 and intent != "spectral":
        p4_pts -= 9
        p4_notes.append(f"High-luma saturated neon clipping ({neon_clip_pct*100:.2f}% > 2%); route highlights through AgX path-to-white desaturation (Sobotka).")
    if high_sat_pct > 0.45 and intent != "spectral":
        p4_pts -= 6
        p4_notes.append(f"Broad unmasked saturation ({high_sat_pct*100:.1f}% pixels > 0.65 sat); apply Gurney Gamut Masking unless full-spectrum optics are intended.")
    p4_pts = max(0, p4_pts)
    pillars["gamut_and_agx_restraint"] = {
        "score": p4_pts,
        "max_score": 15,
        "status": "PASS" if p4_pts >= 11 else "WARN",
        "metrics": {
            "mean_sat": round(mean_sat, 4),
            "p90_sat": round(p90_sat, 4),
            "high_sat_pct": round(high_sat_pct, 4),
            "notorious_six_clip_pct": round(neon_clip_pct, 4),
        },
        "notes": p4_notes,
    }
    recommendations.extend(p4_notes)

    # Pillar 5: Interior vs Perimeter Edge Discipline (10 pts)
    p5_pts = 10
    p5_notes: list[str] = []
    if border_to_interior_ratio > 1.35:
        p5_pts -= 8
        p5_notes.append(f"Perimeter edge clutter (border/interior gradient ratio={border_to_interior_ratio:.2f} > 1.35); soften outer boundaries into Lost Edges (Gurney).")
    pillars["interior_vs_edge_discipline"] = {
        "score": p5_pts,
        "max_score": 10,
        "status": "PASS" if p5_pts >= 8 else "WARN",
        "metrics": {
            "interior_grad": round(interior_grad, 5),
            "border_grad": round(border_grad, 5),
            "border_to_interior_ratio": round(border_to_interior_ratio, 4),
        },
        "notes": p5_notes,
    }
    recommendations.extend(p5_notes)

    total_score = sum(p["score"] for p in pillars.values())
    verdict = "PASS" if total_score >= 80 else ("REVIEW" if total_score >= 60 else "REDESIGN")

    report = {
        "image": str(img_path),
        "resolution": f"{orig_w}x{orig_h}",
        "intent": intent,
        "aesthetic_score": total_score,
        "max_score": 100,
        "verdict": verdict,
        "pillars": pillars,
        "recommendations": recommendations,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Critique {verdict} ({total_score}/100) written to: {out_path}")


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hyperrealism Rendering Skill CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_phys = sub.add_parser("physics", help="Query optical constants and evaluate physical equations")
    p_phys.add_argument(
        "--topic",
        required=True,
        choices=["ior", "sellmeier", "blackbody", "fresnel", "snell", "atmosphere", "thinfilm", "sabine", "all"],
    )
    p_phys.add_argument("--wavelength-nm", type=float, default=587.6)
    p_phys.add_argument("--n1", type=float, default=1.000293)
    p_phys.add_argument("--ior", type=float, default=1.333)
    p_phys.add_argument("--angle-deg", type=float, default=45.0)
    p_phys.add_argument("--temp-k", type=float, default=2800.0)
    p_phys.add_argument("--thickness-nm", type=float, default=420.0)
    p_phys.add_argument("--room-volume-m3", type=float, default=120.0)
    p_phys.add_argument("--absorption-sabins", type=float, default=24.0)
    p_phys.add_argument("--output", required=True, help="Output JSON file path")
    p_phys.set_defaults(func=cmd_physics)

    p_route = sub.add_parser("route", help="Probe local engines and recommend optimal rendering stack")
    p_route.add_argument("--domain", required=True, help="Physical phenomenon or material description")
    p_route.add_argument("--scale", required=True, choices=["nm", "mm", "cm", "m", "km", "au"])
    p_route.add_argument("--realtime", required=True, choices=["auto", "yes", "no"])
    p_route.add_argument("--output", required=True, help="Output JSON file path")
    p_route.set_defaults(func=cmd_route)

    p_cap = sub.add_parser("capture-web", help="Capture headless Chrome D3D11 WebGL2 screenshots")
    p_cap.add_argument("--html", required=True, help="Local HTML file path")
    p_cap.add_argument("--queries", required=True, help="Comma-separated query strings per panel")
    p_cap.add_argument("--out-dir", required=True, help="Directory for panel PNGs")
    p_cap.add_argument("--width", type=int, default=1280)
    p_cap.add_argument("--height", type=int, default=800)
    p_cap.add_argument("--timeout", type=int, default=25)
    p_cap.add_argument("--chrome-bin", default=None)
    p_cap.add_argument("--output", required=True, help="Output JSON report path")
    p_cap.set_defaults(func=cmd_capture_web)

    p_comp = sub.add_parser("compose-plate", help="Compose 4 PNGs into a 2x2 A/B comparison plate")
    p_comp.add_argument("--inputs", required=True, help="Comma-separated list of 4 PNG paths")
    p_comp.add_argument("--labels", required=True, help="Pipe- or comma-separated list of 4 panel titles")
    p_comp.add_argument("--title", required=True, help="Top banner title")
    p_comp.add_argument("--panel-width", type=int, default=960)
    p_comp.add_argument("--panel-height", type=int, default=600)
    p_comp.add_argument("--output", required=True, help="Output plate PNG path")
    p_comp.set_defaults(func=cmd_compose_plate)

    p_crit = sub.add_parser("critique", help="Run deterministic perceptual aesthetics & appropriateness critique")
    p_crit.add_argument("--image", required=True, help="Rendered PNG image to critique")
    p_crit.add_argument(
        "--intent",
        default="auto",
        choices=["auto", "moody", "natural", "studio", "macro", "spectral"],
        help="Artistic intent profile controlling exposure and gamut expectations",
    )
    p_crit.add_argument("--output", required=True, help="Output JSON critique report path")
    p_crit.set_defaults(func=cmd_critique)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
