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
    with tempfile.TemporaryDirectory(prefix="hyperrealism_chrome_") as tmp_profile:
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
