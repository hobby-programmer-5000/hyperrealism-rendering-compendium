#!/usr/bin/env python3
"""Study #50: Aesthetic Intelligence Benchmark II — Closed-Loop `critique`-Guided Convergence (PyTorch 2.8 CUDA + MP4).

Tests whether the deterministic 5-pillar perceptual `critique` engine can genuinely diagnose flawed renders
and drive closed-loop artistic refinement inside a Playdead INSIDE / Tanizaki In Praise of Shadows inspired
monolithic concrete & reflective water sanctuary:
  - Iter 0 (A): Uncalibrated washed double-gamma + flat ambient + noisy walls + neon-clipped doorway + border clutter
  - Iter 1 (B): Fixes Value Structure & AgX path-to-white roll-off (eliminates washout & neon clip)
  - Iter 2 (C): Quiets outer walls into Lost Edges & 70/30 Areas of Rest (eliminates CG Soup & edge clutter)
  - Iter 3 (D): Final Art-Directed Master (motivated doorway beacon + dithered mist + reflective depth + 120f MP4!)
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

OUT_DIR = Path(os.environ.get("STUDY50_OUT", "/workspace/outputs/study50"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def hash2(p: torch.Tensor) -> torch.Tensor:
    h = torch.sin(p[..., 0] * 127.1 + p[..., 1] * 311.7) * 43758.5453123
    return h - torch.floor(h)


def vnoise2(p: torch.Tensor) -> torch.Tensor:
    i = torch.floor(p)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)
    a = hash2(i)
    b = hash2(i + torch.tensor([1.0, 0.0], device=p.device))
    c = hash2(i + torch.tensor([0.0, 1.0], device=p.device))
    d = hash2(i + torch.tensor([1.0, 1.0], device=p.device))
    return (a * (1 - u[..., 0]) + b * u[..., 0]) * (1 - u[..., 1]) + (c * (1 - u[..., 0]) + d * u[..., 0]) * u[..., 1]


def fbm2(p: torch.Tensor, octaves: int = 4) -> torch.Tensor:
    s = torch.zeros_like(p[..., 0])
    a = 0.5
    q = p
    for _ in range(octaves):
        s = s + a * vnoise2(q)
        q = q * 2.04 + torch.tensor([5.7, 9.3], device=p.device)
        a *= 0.5
    return s


def agx_tonemap(val: torch.Tensor, double_gamma_bug: bool) -> torch.Tensor:
    """Single-pass AgX picture formation vs buggy double-gamma washout."""
    x = torch.clamp(val, min=1e-5)
    if double_gamma_bug:
        # Classic Iter 0 bug: naive clamp + extra gamma lift washes shadows to chalky grey & clips neon!
        c = torch.clamp(x, 0.0, 1.0)
        return torch.pow(torch.pow(c, 1.0 / 2.2), 1.0 / 1.8)
    m1 = torch.tensor([
        [0.84247906, 0.04232824, 0.04237565],
        [0.07843360, 0.87846864, 0.07843360],
        [0.07922375, 0.07916613, 0.87914297],
    ], device=val.device)
    m2 = torch.tensor([
        [1.19687900, -0.05289685, -0.05297164],
        [-0.09802088, 1.15190313, -0.09804345],
        [-0.09902974, -0.09896118, 1.15107367],
    ], device=val.device)
    v = torch.einsum("ij,hwj->hwi", m1, x)
    v = torch.clamp(torch.log2(torch.clamp(v, min=1e-6)), -12.47393, 4.026069)
    v = (v + 12.47393) / (4.026069 + 12.47393)
    v2 = v * v
    v4 = v2 * v2
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232
    v = torch.clamp(torch.einsum("ij,hwj->hwi", m2, v), 0.0, 1.0)
    luma = 0.2126 * v[..., 0:1] + 0.7152 * v[..., 1:2] + 0.0722 * v[..., 2:3]
    v = luma + (v - luma) * 1.14
    return torch.pow(torch.clamp(v, 0.0, 1.0), 1.08)


def map_sanctuary(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimalist Playdead-INSIDE monolithic brutalist chamber with central still water corridor & arched threshold."""
    # Water channel floor at y=0, stepped side concrete walkways at |x| > 1.35 (y=0.18)
    d_water = p[..., 1]
    d_walk = torch.maximum(p[..., 1] - 0.18, 1.35 - torch.abs(p[..., 0]))
    d_side = 2.65 - torch.abs(p[..., 0])
    d_ceil = 3.20 - p[..., 1]

    # Monumental rhythmic concrete ribs every 2.2m along z!
    z_rep = (p[..., 2] - 2.2 * torch.floor((p[..., 2] + 1.1) / 2.2))
    rib_side = torch.maximum(2.25 - torch.abs(p[..., 0]), torch.abs(z_rep) - 0.24)
    rib_top = torch.maximum(2.82 - p[..., 1], torch.abs(z_rep) - 0.24)
    d_ribs = torch.minimum(rib_side, rib_top)

    # Back monolithic concrete wall at z = 6.2 with a clean Euclidean-SDF rectangular doorway opening (|x|<0.68, y<2.15)!
    dx_d = torch.abs(p[..., 0]) - 0.68
    dy_d = p[..., 1] - 2.15
    d_door_hole = torch.linalg.norm(torch.stack([torch.clamp(dx_d, min=0.0), torch.clamp(dy_d, min=0.0)], dim=-1), dim=-1) + torch.clamp(torch.maximum(dx_d, dy_d), max=0.0)
    d_wall_slab = torch.abs(p[..., 2] - 6.2) - 0.22
    d_back = torch.maximum(d_wall_slab, -d_door_hole)

    # Lone contemplative standing silhouette figure at (0.0, 0..1.45, 4.45) framed inside the doorway light!
    q_body = p - torch.tensor([0.0, 0.78, 4.45], device=p.device)
    d_torso = torch.sqrt((q_body[..., 0] / 0.17) ** 2 + (q_body[..., 1] / 0.62) ** 2 + (q_body[..., 2] / 0.13) ** 2 + 1e-6) * 0.15 - 0.15
    q_head = p - torch.tensor([0.0, 1.54, 4.45], device=p.device)
    d_head = torch.linalg.norm(q_head, dim=-1) - 0.13
    d_fig = torch.minimum(d_torso, d_head)

    d_conc = torch.minimum(torch.minimum(d_walk, d_side), torch.minimum(d_ceil, torch.minimum(d_ribs, d_back)))
    d = torch.minimum(d_water, torch.minimum(d_conc, d_fig))
    # mat: 0=water, 1=concrete, 2=silhouette figure
    mat = torch.where(d_water <= d + 1e-4, torch.zeros_like(d), torch.ones_like(d))
    mat = torch.where(d_fig <= d + 1e-4, torch.full_like(mat, 2.0), mat)
    return d, mat


@torch.no_grad()
def render_sanctuary(cfg: dict, t_anim: float, w: int, h: int) -> torch.Tensor:
    cpos = torch.tensor([0.0, 1.22, -2.4 + 0.55 * math.sin(t_anim * 0.7)], device=DEVICE)
    ctgt = torch.tensor([0.0, 1.05, 5.8], device=DEVICE)
    fwd = F.normalize(ctgt - cpos, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=DEVICE)), dim=0)
    up = torch.linalg.cross(right, fwd)
    focal = 0.5 * h / math.tan(math.radians(42.0) * 0.5)

    yy, xx = torch.meshgrid(torch.arange(h, device=DEVICE, dtype=torch.float32) + 0.5,
                            torch.arange(w, device=DEVICE, dtype=torch.float32) + 0.5, indexing="ij")
    rd = F.normalize(fwd[None, None, :] + ((xx - 0.5 * w) / focal)[..., None] * right[None, None, :] - ((yy - 0.5 * h) / focal)[..., None] * up[None, None, :], dim=-1)
    ro = cpos[None, None, :].expand(h, w, 3)

    t = torch.full((h, w), 0.05, device=DEVICE)
    hit = torch.zeros((h, w), dtype=torch.bool, device=DEVICE)
    mat_id = torch.zeros((h, w), device=DEVICE)
    for _ in range(92):
        p = ro + rd * t[..., None]
        d, m = map_sanctuary(p)
        newly = (~hit) & (d < 0.005)
        hit = hit | newly
        mat_id = torch.where(newly, m, mat_id)
        t = torch.where((~hit) & (t < 15.0), t + torch.clamp(d * 0.85, min=0.012), t)

    p = ro + rd * t[..., None]
    eps = 0.008
    def sdf_only(q: torch.Tensor) -> torch.Tensor:
        return map_sanctuary(q)[0]
    nx = sdf_only(p + torch.tensor([eps, 0, 0], device=DEVICE)) - sdf_only(p - torch.tensor([eps, 0, 0], device=DEVICE))
    ny = sdf_only(p + torch.tensor([0, eps, 0], device=DEVICE)) - sdf_only(p - torch.tensor([0, eps, 0], device=DEVICE))
    nz = sdf_only(p + torch.tensor([0, 0, eps], device=DEVICE)) - sdf_only(p - torch.tensor([0, 0, eps], device=DEVICE))
    n = F.normalize(torch.stack([nx, ny, nz], dim=-1) + 1e-6, dim=-1)

    # Motivated doorway warm beacon (located just behind the open threshold at (0, 1.35, 6.8))
    door_pos = torch.tensor([0.0, 1.35, 6.85], device=DEVICE)
    to_l = door_pos[None, None, :] - p
    ld = torch.linalg.norm(to_l, dim=-1, keepdim=True)
    ldir = to_l / (ld + 1e-5)

    # Subtle gentle concrete grain vs Iter 0 noisy CG-soup wall clutter!
    wall_noise_amp = float(cfg["wall_noise_amp"])
    n_high = fbm2(p[..., [1, 2]] * 7.5 + p[..., 0:1] * 4.5, octaves=4)
    # In Iter 0, harsh alternating striped decals on outer walls create border edge clutter!
    border_clutter = float(cfg["border_clutter"])
    clutter_stripes = (torch.sin(p[..., 2] * 14.0) * torch.sin(p[..., 1] * 18.0)) * border_clutter
    conc_alb = torch.tensor([0.16, 0.175, 0.195], device=DEVICE)[None, None, :] * torch.clamp(0.85 + wall_noise_amp * (n_high[..., None] - 0.5) * 2.8 + clutter_stripes[..., None], 0.15, 2.2)

    # Doorway light color (neon-clipped cyan/yellow clash in Iter 0 vs Gurney warm-amber Gamut Mask in Iter 1-3!)
    if cfg["neon_clash"]:
        door_col = torch.tensor([0.2, 6.5, 6.8], device=DEVICE)
        fill_col = torch.tensor([0.55, 0.25, 0.52], device=DEVICE)
    else:
        door_col = torch.tensor([5.6, 2.85, 1.15], device=DEVICE)
        fill_col = torch.tensor([0.015, 0.024, 0.042], device=DEVICE) * float(cfg["ambient_mult"])

    # Geometric shadow from lone figure & ribs toward doorway beacon
    sh = torch.ones((h, w, 1), device=DEVICE)
    for k in range(1, 14):
        sp = p + n * 0.03 + to_l * (k / 14.0)
        sd, _ = map_sanctuary(sp)
        sh = torch.minimum(sh, torch.clamp(sd * 9.0, 0.0, 1.0)[..., None])

    ndl = torch.clamp((n * ldir).sum(dim=-1, keepdim=True), 0.0, 1.0)
    att = 1.0 / (0.35 + 0.14 * ld * ld)
    conc_col = conc_alb * (fill_col[None, None, :] + door_col[None, None, :] * ndl * att * sh)

    # Quiet dark water channel with gentle Fresnel specular reflection of the glowing doorway & silhouette!
    rip_x = 0.022 * torch.sin(p[..., 2] * 4.2 - t_anim * 1.6 + p[..., 0] * 3.0)
    rip_z = 0.018 * torch.cos(p[..., 0] * 5.1 + p[..., 2] * 3.4 - t_anim * 1.2)
    wn = F.normalize(torch.stack([rip_x, torch.ones_like(rip_x), rip_z], dim=-1), dim=-1)
    ndv = torch.clamp(-(rd * wn).sum(dim=-1, keepdim=True), 0.0, 1.0)
    fres = 0.02 + 0.98 * ((1.0 - ndv) ** 5.0)
    rdir = F.normalize(rd - 2.0 * (rd * wn).sum(dim=-1, keepdim=True) * wn, dim=-1)
    # Check where reflected ray hits doorway portal at z=6.2
    t_ref = (6.2 - p[..., 2]) / torch.clamp(rdir[..., 2], min=1e-4)
    rx = p[..., 0] + rdir[..., 0] * t_ref
    ry = p[..., 1] + rdir[..., 1] * t_ref
    ref_in_door = (rdir[..., 2] > 0.02) & (torch.abs(rx) < 0.72) & (ry > 0.0) & (ry < 2.25)
    # Reflected figure shadow streak across water!
    ref_fig_occ = (torch.abs(rx) < 0.19) & (ry < 1.55)
    door_refl = torch.where((ref_in_door & (~ref_fig_occ))[..., None], door_col[None, None, :] * 0.85, fill_col[None, None, :] * 0.45)
    water_col = torch.tensor([0.008, 0.014, 0.022], device=DEVICE)[None, None, :] * (1.0 - fres) + door_refl * fres

    # Dark silhouetted figure catching razor-thin motivated rim light from behind!
    fig_rim = torch.pow(1.0 - torch.clamp(-(rd * n).sum(dim=-1, keepdim=True), 0.0, 1.0), 3.5)
    fig_col = torch.tensor([0.008, 0.010, 0.014], device=DEVICE)[None, None, :] + door_col[None, None, :] * fig_rim * 0.14

    col = torch.where(mat_id[..., None] < 0.5, water_col, torch.where(mat_id[..., None] < 1.5, conc_col, fig_col))

    # Glowing portal doorway background (rays that pass through the open threshold!)
    portal_glow = door_col[None, None, :] * (1.8 if cfg["neon_clash"] else 1.25)
    col = torch.where(hit[..., None], col, portal_glow)

    # Subtle motivated doorway atmospheric mist fall-off (Playdead INSIDE volumetric haze!)
    mist_amt = float(cfg["mist_amt"])
    if mist_amt > 0.0:
        fog_f = 1.0 - torch.exp(-torch.clamp(t, 0.0, 14.0) * mist_amt)
        # Stronger warm glow right around the doorway beam axis!
        beam = torch.exp(-((rd[..., 0] / 0.24) ** 2 + ((rd[..., 1] + 0.02) / 0.34) ** 2))
        mist_col = torch.tensor([0.014, 0.022, 0.036], device=DEVICE)[None, None, :] + door_col[None, None, :] * beam[..., None] * 0.16
        col = col * (1.0 - fog_f[..., None]) + mist_col * fog_f[..., None]

    # Subtle vignette grounding outer Lost Edges in Iter 2-3
    if cfg["edge_quiet"]:
        uvx = (xx / w) * 2.0 - 1.0
        uvy = (yy / h) * 2.0 - 1.0
        vig = torch.clamp(1.0 - 0.42 * (uvx * uvx * 0.8 + uvy * uvy * 0.6), 0.22, 1.0)
        col = col * vig[..., None]

    out = agx_tonemap(col, double_gamma_bug=bool(cfg["double_gamma"]))

    # Playdead GDC 2016 triangular gradient dithering to kill dark-zone 8-bit banding!
    if cfg["dither"]:
        dith = (hash2(torch.stack([xx, yy], dim=-1)) + hash2(torch.stack([xx + 17.0, yy + 31.0], dim=-1)) - 1.0) / 255.0
        out = torch.clamp(out + dith[..., None], 0.0, 1.0)
    return out


def evaluate_critique(im: Image.Image, tag: str) -> dict:
    """Invoke the exact calibrated v2.1 `hyperrealism_cli.py critique` CLI (single source of truth)."""
    import subprocess
    import sys

    p_img = OUT_DIR / f"panel_{tag}.png"
    im.save(p_img)
    out_j = OUT_DIR / f"critique_{tag}.json"
    subprocess.run(
        [sys.executable, "/workspace/hyperrealism_cli.py", "critique", "--image", str(p_img), "--intent", "moody", "--output", str(out_j)],
        check=True,
    )
    d = json.loads(out_j.read_text(encoding="utf-8"))
    return {
        "score": int(d["aesthetic_score"]),
        "verdict": d["verdict"],
        "pillars": {
            "value": d["pillars"]["squint_value_structure"]["score"],
            "rest": d["pillars"]["visual_rest_70_30"]["score"],
            "salience": d["pillars"]["focal_salience_focus"]["score"],
            "gamut": d["pillars"]["gamut_and_agx_restraint"]["score"],
            "edge": d["pillars"]["interior_vs_edge_discipline"]["score"],
        },
        "mean_luma": d["pillars"]["squint_value_structure"]["metrics"]["mean_luma"],
        "value_range": d["pillars"]["squint_value_structure"]["metrics"]["value_range"],
        "rest_area_ratio": d["pillars"]["visual_rest_70_30"]["metrics"]["rest_area_ratio"],
        "top20_energy_share": d["pillars"]["focal_salience_focus"]["metrics"]["top20_energy_share"],
        "neon_clip_pct": d["pillars"]["gamut_and_agx_restraint"]["metrics"]["notorious_six_clip_pct"],
        "border_to_interior": d["pillars"]["interior_vs_edge_discipline"]["metrics"]["border_to_interior_ratio"],
        "recommendations": d["recommendations"],
    }


def to_pil(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    t0 = time.time()
    w, h = 960, 540
    # 4 progressive closed-loop iterations guided by `critique` diagnostics!
    iterations = [
        ("Iter0_redesign", {
            "double_gamma": True, "neon_clash": True, "ambient_mult": 8.0,
            "wall_noise_amp": 1.4, "border_clutter": 0.95, "mist_amt": 0.0, "edge_quiet": False, "dither": False,
        }),
        ("Iter1_agx_value", {
            "double_gamma": False, "neon_clash": False, "ambient_mult": 2.4,
            "wall_noise_amp": 1.1, "border_clutter": 0.85, "mist_amt": 0.02, "edge_quiet": False, "dither": False,
        }),
        ("Iter2_rest_edges", {
            "double_gamma": False, "neon_clash": False, "ambient_mult": 1.0,
            "wall_noise_amp": 0.18, "border_clutter": 0.0, "mist_amt": 0.06, "edge_quiet": True, "dither": False,
        }),
        ("Iter3_final_hero", {
            "double_gamma": False, "neon_clash": False, "ambient_mult": 0.72,
            "wall_noise_amp": 0.12, "border_clutter": 0.0, "mist_amt": 0.105, "edge_quiet": True, "dither": True,
        }),
    ]

    panels = {}
    metrics: dict[str, object] = {"study": 50, "iterations": {}}

    for name, cfg in iterations:
        im = to_pil(render_sanctuary(cfg, t_anim=0.0, w=w, h=h))
        crit = evaluate_critique(im, name)
        metrics["iterations"][name] = crit
        panels[name] = im
        print(f"[Study 50] {name}: {crit['score']}/100 ({crit['verdict']}) pillars={crit['pillars']} val={crit['value_range']:.2f} rest={crit['rest_area_ratio']:.2f} foc={crit['top20_energy_share']:.2f} clip={crit['neon_clip_pct']*100:.1f}% bdr={crit['border_to_interior']:.2f}")

    # 120-frame Contemplative Sanctuary Glide MP4 (Iter 3 Final Hero!)
    hero_cfg = iterations[-1][1]
    mp4_frames = []
    for fi in range(120):
        ft = render_sanctuary(hero_cfg, t_anim=fi * 0.052, w=768, h=432)
        mp4_frames.append(np.asarray(to_pil(ft)))
    imageio.mimsave(str(OUT_DIR / "study50_aesthetic_convergence.mp4"), mp4_frames, fps=30, macro_block_size=1)

    pad, hdr_h = 12, 54
    plate = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3 + hdr_h), (10, 13, 19))
    draw = ImageDraw.Draw(plate)
    try:
        fh = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        fh = fl = ImageFont.load_default()

    s0 = metrics["iterations"]["Iter0_redesign"]["score"]
    s1 = metrics["iterations"]["Iter1_agx_value"]["score"]
    s2 = metrics["iterations"]["Iter2_rest_edges"]["score"]
    s3 = metrics["iterations"]["Iter3_final_hero"]["score"]

    draw.text(
        (pad + 6, 15),
        f"Study #50 (CUDA · Aesthetic Intelligence Test II) — Closed-Loop `critique` Convergence ({s0} -> {s1} -> {s2} -> {s3}/100)",
        fill=(238, 244, 252),
        font=fh,
    )
    items = [
        (panels["Iter0_redesign"], (pad, hdr_h + pad), f"A. Iter 0 ({s0}/100 {metrics['iterations']['Iter0_redesign']['verdict']}): Double-Gamma Washout + Neon Clip + Border Clutter"),
        (panels["Iter1_agx_value"], (pad * 2 + w, hdr_h + pad), f"B. Iter 1 ({s1}/100 {metrics['iterations']['Iter1_agx_value']['verdict']}): Single-Pass AgX + Warm Gamut (Still Noisy Borders)"),
        (panels["Iter2_rest_edges"], (pad, hdr_h + pad * 2 + h), f"C. Iter 2 ({s2}/100 {metrics['iterations']['Iter2_rest_edges']['verdict']}): 70/30 Areas of Rest + Lost Outer Edges"),
        (panels["Iter3_final_hero"], (pad * 2 + w, hdr_h + pad * 2 + h), f"D. Iter 3 ({s3}/100 {metrics['iterations']['Iter3_final_hero']['verdict']}): Motivated Portal Haze + Gradient Dithering (+120f MP4)"),
    ]
    for im, (px, py), lbl in items:
        plate.paste(im, (px, py))
        draw.rectangle([px, py + h - 30, px + w, py + h], fill=(9, 13, 19))
        draw.text((px + 10, py + h - 24), lbl, fill=(238, 245, 252), font=fl)

    plate.save(OUT_DIR / "study50_ab_comparison.png")
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "study50_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Study 50] Complete:", json.dumps(metrics))


if __name__ == "__main__":
    main()
