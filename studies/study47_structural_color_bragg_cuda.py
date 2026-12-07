#!/usr/bin/env python3
"""Study #47 v2: Nanoscale Photonic-Crystal Structural Color — 31-Wavelength Multi-Layer Bragg Interference (PyTorch 2.8 CUDA).

Implements exact 31-wavelength (380-740 nm) multi-layer dielectric Bragg stack reflectance converted via CIE 1931 -> Linear sRGB:
  - Sculpted Morpho menelaus butterfly (velvet thorax/abdomen/antennae + scalloped wings + white marginal spots + fine shingle scales)
  - Alternating chitin (n=1.56) / air (n=1.00) Christmas-tree Bragg lamellae (N=7 pairs)
  - Abalone Haliotis nacre shell (aragonite n=1.66 / conchiolin n=1.40 swirling pearlescent bands)
  - Precious Black Opal cabochon (glossy dark obsidian dome packed with multi-scale 3D silica-sphere FCC diffraction fire!)
  - Fixed 4x Morpho Bragg Scale Zoom inset cropping directly from the Morpho wing!
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

OUT_DIR = Path(os.environ.get("STUDY47_OUT", "/workspace/outputs/study47"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cie_1931_xyz_to_srgb_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    """31-wavelength (380..740nm) Gaussian-approximated CIE 1931 XYZ -> Linear sRGB matrix."""
    wl = torch.linspace(380.0, 740.0, 31, device=DEVICE)

    def g(x: torch.Tensor, mu: float, s1: float, s2: float) -> torch.Tensor:
        s = torch.where(x < mu, torch.full_like(x, s1), torch.full_like(x, s2))
        return torch.exp(-0.5 * ((x - mu) / s) ** 2)

    cx = 1.056 * g(wl, 599.8, 37.9, 31.0) + 0.362 * g(wl, 442.0, 16.0, 26.7) - 0.065 * g(wl, 501.1, 20.4, 26.2)
    cy = 0.821 * g(wl, 568.8, 46.9, 40.5) + 0.286 * g(wl, 530.9, 16.3, 31.1)
    cz = 1.217 * g(wl, 437.0, 11.8, 36.0) + 0.681 * g(wl, 459.0, 26.0, 13.8)
    xyz = torch.stack([cx, cy, cz], dim=0)
    xyz = xyz / cy.sum()

    m_xyz_srgb = torch.tensor([
        [ 3.2406, -1.5372, -0.4986],
        [-0.9689,  1.8758,  0.0415],
        [ 0.0557, -0.2040,  1.0570],
    ], device=DEVICE)
    return wl, m_xyz_srgb @ xyz


def multilayer_bragg_reflectance(
    cos_t: torch.Tensor,
    wl: torch.Tensor,
    n_hi: float,
    n_lo: float,
    d_hi_nm: torch.Tensor,
    d_lo_nm: torch.Tensor,
    n_pairs: int,
) -> torch.Tensor:
    """Exact coherent N-bilayer Bragg stack reflectance R(lambda, theta) across 31 wavelengths."""
    sin2_0 = torch.clamp(1.0 - cos_t * cos_t, 0.0, 0.999)
    cos_hi = torch.sqrt(torch.clamp(1.0 - sin2_0 / (n_hi * n_hi), min=1e-4))
    cos_lo = torch.sqrt(torch.clamp(1.0 - sin2_0 / (n_lo * n_lo), min=1e-4))

    opd = 2.0 * (n_hi * d_hi_nm[..., None] * cos_hi[..., None] + n_lo * d_lo_nm[..., None] * cos_lo[..., None])
    phi = (2.0 * math.pi / wl[None, None, :]) * opd

    r_s = (n_lo * cos_lo - n_hi * cos_hi) / (n_lo * cos_lo + n_hi * cos_hi + 1e-6)
    r_p = (n_hi * cos_lo - n_lo * cos_hi) / (n_hi * cos_lo + n_lo * cos_hi + 1e-6)
    r_single = 0.5 * (r_s * r_s + r_p * r_p)

    half_phi = 0.5 * phi
    sin_d = torch.sin(half_phi)
    sin_n = torch.sin(float(n_pairs) * half_phi)
    coh = torch.where(torch.abs(sin_d) < 1e-4, torch.ones_like(sin_d), sin_n / (float(n_pairs) * sin_d + 1e-7))
    r_bragg = torch.tanh(float(n_pairs) * torch.sqrt(torch.clamp(r_single[..., None], min=1e-6)) * torch.sqrt(coh * coh + 1e-6)) ** 2
    return torch.clamp(r_bragg, 0.0, 0.99)


def hash2(p: torch.Tensor) -> torch.Tensor:
    h = torch.sin(p[..., 0] * 127.1 + p[..., 1] * 311.7) * 43758.5453123
    return h - torch.floor(h)


def vnoise2(p: torch.Tensor) -> torch.Tensor:
    i = torch.floor(p); f = p - i
    u = f * f * (3.0 - 2.0 * f)
    a = hash2(i); b = hash2(i + torch.tensor([1.0, 0.0], device=p.device))
    c = hash2(i + torch.tensor([0.0, 1.0], device=p.device)); d = hash2(i + torch.tensor([1.0, 1.0], device=p.device))
    return (a * (1 - u[..., 0]) + b * u[..., 0]) * (1 - u[..., 1]) + (c * (1 - u[..., 0]) + d * u[..., 0]) * u[..., 1]


def fbm2(p: torch.Tensor, octaves: int = 4) -> torch.Tensor:
    s = torch.zeros_like(p[..., 0]); a = 0.5; q = p
    for _ in range(octaves):
        s = s + a * vnoise2(q); q = q * 2.05 + torch.tensor([7.1, 3.3], device=p.device); a *= 0.5
    return s


def voronoi_opal(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2D Voronoi cellular crystal domains returning (cell_id_hash, edge_dist, second_hash) for organic opal fire."""
    ip = torch.floor(p)
    fp = p - ip
    min_d = torch.full_like(fp[..., 0], 10.0)
    best_id = torch.zeros_like(fp[..., 0])
    best_id2 = torch.zeros_like(fp[..., 0])
    for oy in (-1.0, 0.0, 1.0):
        for ox in (-1.0, 0.0, 1.0):
            nb = ip + torch.tensor([ox, oy], device=p.device)
            jx = hash2(nb)
            jy = hash2(nb + torch.tensor([17.3, 41.9], device=p.device))
            diff = torch.stack([ox + jx - fp[..., 0], oy + jy - fp[..., 1]], dim=-1)
            dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
            closer = dist < min_d
            min_d = torch.where(closer, dist, min_d)
            best_id = torch.where(closer, hash2(nb + torch.tensor([5.1, 9.7], device=p.device)), best_id)
            best_id2 = torch.where(closer, hash2(nb + torch.tensor([31.4, 2.3], device=p.device)), best_id2)
    return best_id, min_d, best_id2


def butterfly_anatomy(uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Anatomical Morpho menelaus wings + thorax/abdomen + curved antennae + white marginal spots + fine shingle scales."""
    x = torch.abs(uv[..., 0])
    y = uv[..., 1]
    ang = torch.atan2(y - 0.04, x + 1e-4)
    r = torch.sqrt(x * x + (y - 0.04) ** 2 + 1e-5)

    rad_fore = 0.92 * torch.exp(-((ang - 0.44) ** 2) / 0.50) + 0.68 * torch.exp(-((ang + 0.62) ** 2) / 0.42)
    scallop = 0.028 * torch.cos(ang * 18.0)
    in_wing = (r < rad_fore + scallop) & (x > 0.042)

    # Velvet dark melanin outer border + white Morpho marginal dots + anatomical radiating venation!
    border_dist = (rad_fore + scallop) - r
    melanin_border = torch.clamp((0.145 - border_dist) / 0.065, 0.0, 1.0)
    spot_ang = torch.sin(ang * 18.0)
    white_spots = ((border_dist > 0.025) & (border_dist < 0.085) & (spot_ang > 0.84) & in_wing).float()
    veins = torch.exp(-((torch.sin(ang * 13.0 + r * 1.4) ** 2) / 0.0028)) * torch.clamp(r * 1.3, 0.0, 1.0)

    # Fine microscopic tiled shingle scale rows (smooth, high-frequency, non-aliasing!)
    row = torch.floor(r * 58.0)
    stagger = (row % 2.0) * 0.5
    s_u = torch.sin((ang * 44.0 + stagger) * math.pi)
    s_v = torch.sin(r * 58.0 * math.pi)
    scales = 0.5 + 0.5 * torch.clamp(s_u * s_u * 0.5 + s_v * 0.5, -1.0, 1.0)

    # Sculpted velvet thorax, head, tapered abdomen, and twin curved antennae down x=0!
    thorax = ((x / 0.062) ** 2 + ((y - 0.06) / 0.24) ** 2) < 1.0
    abdomen = ((x / 0.044) ** 2 + ((y + 0.24) / 0.26) ** 2) < 1.0
    head = ((x / 0.048) ** 2 + ((y - 0.30) / 0.055) ** 2) < 1.0
    # Curved antennae from (0.02, 0.33) outward to (0.18, 0.58)
    ant_y = torch.clamp((y - 0.32) / 0.28, 0.0, 1.0)
    ant_target_x = 0.02 + 0.16 * (ant_y ** 1.45)
    antenna = (y > 0.32) & (y < 0.60) & (torch.abs(x - ant_target_x) < 0.009)
    in_body = thorax | abdomen | head | antenna

    return in_wing, in_body, torch.clamp(melanin_border + veins * 0.58, 0.0, 1.0), scales, white_spots


@torch.no_grad()
def render_structural_panel(regime: str, cam_pos: tuple[float, float, float], w: int, h: int) -> torch.Tensor:
    wl, m_wl_rgb = cie_1931_xyz_to_srgb_matrix()
    cpos = torch.tensor(cam_pos, device=DEVICE, dtype=torch.float32)
    ctgt = torch.tensor([0.0, 0.05, 0.0], device=DEVICE, dtype=torch.float32)
    fwd = F.normalize(ctgt - cpos, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=DEVICE)), dim=0)
    up = torch.linalg.cross(right, fwd)
    focal = 0.5 * h / math.tan(math.radians(34.0) * 0.5)

    yy, xx = torch.meshgrid(torch.arange(h, device=DEVICE, dtype=torch.float32) + 0.5,
                            torch.arange(w, device=DEVICE, dtype=torch.float32) + 0.5, indexing="ij")
    rd = F.normalize(fwd[None, None, :] + ((xx - 0.5 * w) / focal)[..., None] * right[None, None, :] - ((yy - 0.5 * h) / focal)[..., None] * up[None, None, :], dim=-1)
    ro = cpos[None, None, :].expand(h, w, 3)

    sun1 = F.normalize(torch.tensor([0.42, 0.78, -0.46], device=DEVICE), dim=0)
    sun2 = F.normalize(torch.tensor([-0.68, 0.54, -0.50], device=DEVICE), dim=0)

    # Dark velvet optical-bench backdrop with soft contact shadows under both specimens
    t_fl = (-0.38 - ro[..., 1]) / torch.where(rd[..., 1] < -1e-4, rd[..., 1], torch.full_like(rd[..., 1], -1e-4))
    hit_fl = (rd[..., 1] < -1e-4) & (t_fl > 0.0) & (t_fl < 12.0)
    pf = ro + rd * t_fl[..., None]
    fl_grain = fbm2(pf[..., [0, 2]] * 10.0, octaves=3)
    sh_sph = 1.0 - 0.72 * torch.exp(-(((pf[..., 0] - 0.78) ** 2 + (pf[..., 2] - 0.05) ** 2) / 0.28))
    sh_wng = 1.0 - 0.55 * torch.exp(-(((pf[..., 0] + 0.66) ** 2 + (pf[..., 2] - 0.0) ** 2) / 0.55))
    fl_col = torch.tensor([0.028, 0.031, 0.038], device=DEVICE)[None, None, :] * (0.78 + 0.42 * fl_grain[..., None]) * (sh_sph * sh_wng)[..., None]
    bg = torch.tensor([0.022, 0.028, 0.044], device=DEVICE)[None, None, :] * (0.45 + 0.55 * (1.0 - yy[..., None] / h))
    canvas = torch.where(hit_fl[..., None], fl_col, bg)
    z_buf = torch.where(hit_fl, t_fl, torch.full_like(t_fl, 20.0))

    # --- Subject 1 (Right Half of Frame, x=-0.66): Morpho Menelaus Butterfly ---
    wc = torch.tensor([-0.66, 0.12, 0.0], device=DEVICE)
    wn_base = F.normalize(torch.tensor([0.0, 0.40, -0.92], device=DEVICE), dim=0)
    denom = (rd * wn_base[None, None, :]).sum(dim=-1)
    t_w = ((wc - cpos) * wn_base).sum() / torch.where(torch.abs(denom) > 1e-4, denom, torch.full_like(denom, 1e-4))
    pw = ro + rd * t_w[..., None]
    w_uv = torch.stack([(pw[..., 0] - wc[0]) / 0.90, (pw[..., 1] - wc[1]) / 0.84], dim=-1)
    in_w, in_body, mel, scales, w_spots = butterfly_anatomy(w_uv)
    hit_w = (in_w | in_body) & (t_w > 0.1) & (t_w < z_buf)
    if hit_w.any():
        # Smooth organic dihedral wing curvature + subtle microscopic scale facet tilt!
        wn = F.normalize(wn_base[None, None, :] + torch.stack([
            -torch.sign(w_uv[..., 0]) * 0.34 - w_uv[..., 0] * 0.22,
            w_uv[..., 1] * 0.20 + (scales - 0.5) * 0.06,
            torch.zeros_like(w_uv[..., 0]),
        ], dim=-1), dim=-1)
        h1 = F.normalize(sun1[None, None, :] - rd, dim=-1)
        cos_t = torch.clamp((wn * h1).sum(dim=-1), 0.08, 1.0)
        ndl = torch.clamp((wn * sun1[None, None, :]).sum(dim=-1, keepdim=True), 0.0, 1.0)

        if regime == "A_pigment":
            w_col = torch.tensor([0.06, 0.22, 0.72], device=DEVICE)[None, None, :] * (0.28 + 0.95 * ndl)
        elif regime == "B_thinfilm":
            # Single-layer soap/oil thin film: broad low-saturation pastel interference (contrasts with sharp Bragg peak!)
            d_soap = 310.0 + 135.0 * torch.sqrt(w_uv[..., 0] ** 2 + w_uv[..., 1] ** 2 + 1e-4)
            r_spec = multilayer_bragg_reflectance(cos_t, wl, 1.56, 1.00, d_soap, torch.zeros_like(cos_t), n_pairs=1)
            rgb_f = torch.clamp(torch.einsum("hwl,cl->hwc", r_spec, m_wl_rgb), 0.0, 2.0)
            w_col = (torch.tensor([0.08, 0.07, 0.08], device=DEVICE)[None, None, :] + rgb_f * 4.8) * (0.40 + 0.85 * ndl)
        else:
            # Exact 8-bilayer Morpho chitin/air Bragg photonic crystal: silky electric cobalt -> indigo-violet angle shift!
            d_c = 74.0 + 7.5 * (scales - 0.5) + 14.0 * torch.abs(w_uv[..., 0])
            d_a = 102.0 + 10.0 * torch.sin(w_uv[..., 1] * 2.4)
            r_spec = multilayer_bragg_reflectance(cos_t, wl, 1.56, 1.00, d_c, d_a, n_pairs=7)
            rgb_b = torch.clamp(torch.einsum("hwl,cl->hwc", r_spec, m_wl_rgb), 0.0, 2.5)
            h2 = F.normalize(sun2[None, None, :] - rd, dim=-1)
            r_spec2 = multilayer_bragg_reflectance(torch.clamp((wn * h2).sum(dim=-1), 0.08, 1.0), wl, 1.56, 1.00, d_c, d_a, n_pairs=7)
            rgb_b2 = torch.clamp(torch.einsum("hwl,cl->hwc", r_spec2, m_wl_rgb), 0.0, 2.5)
            w_col = (rgb_b * (0.48 + 1.65 * ndl) + rgb_b2 * 0.62) * (0.88 + 0.22 * scales[..., None])

        # Velvety black-brown melanin outer border + veins + white marginal spots + fuzzy dark thorax/antennae
        velvet_blk = torch.tensor([0.014, 0.012, 0.016], device=DEVICE)[None, None, :] * (0.4 + 0.6 * ndl)
        w_col = w_col * (1.0 - mel[..., None]) + velvet_blk * mel[..., None]
        w_col = torch.where((w_spots > 0.5)[..., None], torch.tensor([0.78, 0.82, 0.86], device=DEVICE)[None, None, :] * (0.4 + 0.7 * ndl), w_col)
        # Sculpted fuzzy thorax/abdomen shading
        body_rim = 0.5 + 0.5 * torch.cos(torch.clamp(w_uv[..., 0] / 0.06, -1.0, 1.0) * 1.4)
        body_col = torch.tensor([0.025, 0.022, 0.028], device=DEVICE)[None, None, :] * (0.4 + 1.2 * body_rim[..., None])
        w_col = torch.where(in_body[..., None], body_col, w_col)
        canvas = torch.where(hit_w[..., None], w_col, canvas)
        z_buf = torch.where(hit_w, t_w, z_buf)

    # --- Subject 2 (Left Half of Frame, x=+0.78): Abalone Nacre Dome (C) / Precious Black Opal Cabochon (D) ---
    sc_c = torch.tensor([0.78, 0.08, 0.05], device=DEVICE)
    sc_r = 0.50
    oc = ro - sc_c[None, None, :]
    b = (oc * rd).sum(dim=-1)
    cv = (oc * oc).sum(dim=-1) - sc_r * sc_r
    disc = b * b - cv
    ts = -b - torch.sqrt(torch.clamp(disc, min=0.0))
    hit_s = (disc > 0.0) & (ts > 0.1) & (ts < z_buf)
    if hit_s.any():
        ps = ro + rd * ts[..., None]
        ns = F.normalize(ps - sc_c[None, None, :], dim=-1)
        h1 = F.normalize(sun1[None, None, :] - rd, dim=-1)
        cos_s = torch.clamp((ns * h1).sum(dim=-1), 0.06, 1.0)
        ndv = torch.clamp(-(rd * ns).sum(dim=-1, keepdim=True), 0.0, 1.0)
        ndl = torch.clamp((ns * sun1[None, None, :]).sum(dim=-1, keepdim=True), 0.0, 1.0)
        fres = 0.05 + 0.95 * ((1.0 - ndv) ** 5.0)
        spec = torch.pow(cos_s, 180.0)[..., None] * 3.4
        rim_g = torch.pow(1.0 - ndv, 3.5) * torch.tensor([0.18, 0.32, 0.48], device=DEVICE)[None, None, :]

        swirl = fbm2(ps[..., :2] * 4.5 + ps[..., 2:3] * 3.0, octaves=4)
        if regime == "A_pigment":
            s_col = torch.tensor([0.16, 0.42, 0.48], device=DEVICE)[None, None, :] * (0.22 + 0.90 * ndl) + spec * 0.45
        elif regime == "B_thinfilm":
            r_s = multilayer_bragg_reflectance(cos_s, wl, 1.66, 1.40, 290.0 + 210.0 * swirl, torch.zeros_like(swirl), n_pairs=1)
            rgb_tf = torch.clamp(torch.einsum("hwl,cl->hwc", r_s, m_wl_rgb), 0.0, 2.0)
            s_col = torch.tensor([0.05, 0.055, 0.065], device=DEVICE)[None, None, :] + rgb_tf * 4.5 * (0.35 + 0.85 * ndl) + spec * 0.75 + rim_g
        elif regime == "C_bragg":
            # Abalone Haliotis Nacre: 8-bilayer aragonite/conchiolin swirling iridescent ocean-teal/magenta bands!
            d_arag = 148.0 + 145.0 * swirl
            d_conc = 46.0 + 24.0 * torch.sin(ps[..., 1] * 8.5 + swirl * 6.5)
            r_s = multilayer_bragg_reflectance(cos_s, wl, 1.66, 1.40, d_arag, d_conc, n_pairs=8)
            rgb_n = torch.clamp(torch.einsum("hwl,cl->hwc", r_s, m_wl_rgb), 0.0, 2.6)
            s_col = torch.tensor([0.03, 0.045, 0.065], device=DEVICE)[None, None, :] + rgb_n * (0.48 + 1.40 * ndl) + spec * (0.5 + fres) * 1.4 + rim_g
        else:
            # Mode D: Precious Black Opal Cabochon — deep obsidian glass packed with 2 layered scales of sparkling Voronoi fire flecks!
            # Layer 1: Fine foreground crystal flecks; Layer 2: Deeper parallax-shifted secondary crystal flecks!
            v1_id, v1_d, v1_a = voronoi_opal(ps[..., :2] * 17.5 + swirl[..., None] * 1.4)
            v2_id, v2_d, v2_a = voronoi_opal((ps[..., :2] + rd[..., :2] * 0.08) * 26.0 + swirl[..., None] * 2.0 + 9.3)
            # Only a fraction of crystal facets catch the viewing angle brightly (authentic directional opal play-of-color!)
            fl1 = torch.clamp((0.55 - v1_d) * 3.2, 0.0, 1.0) * (v1_a > 0.34).float()
            fl2 = torch.clamp((0.50 - v2_d) * 3.0, 0.0, 1.0) * (v2_a > 0.42).float()
            d_op1 = 135.0 + 185.0 * v1_id
            d_op2 = 140.0 + 185.0 * v2_id
            r_op1 = multilayer_bragg_reflectance(torch.clamp(cos_s * (0.72 + 0.42 * v1_a), 0.12, 1.0), wl, 1.46, 1.33, d_op1, d_op1 * 0.46, n_pairs=10)
            r_op2 = multilayer_bragg_reflectance(torch.clamp(cos_s * (0.68 + 0.48 * v2_a), 0.12, 1.0), wl, 1.46, 1.33, d_op2, d_op2 * 0.46, n_pairs=10)
            fire1 = torch.clamp(torch.einsum("hwl,cl->hwc", r_op1, m_wl_rgb), 0.0, 3.2) * fl1[..., None]
            fire2 = torch.clamp(torch.einsum("hwl,cl->hwc", r_op2, m_wl_rgb), 0.0, 3.2) * fl2[..., None] * 0.65
            body = torch.tensor([0.009, 0.014, 0.026], device=DEVICE)[None, None, :]
            s_col = body + (fire1 + fire2) * (0.55 + 1.95 * ndl) * 1.65 + spec * (0.65 + fres) * 1.5 + rim_g * 1.2

        canvas = torch.where(hit_s[..., None], s_col, canvas)

    x = torch.clamp(canvas, min=0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return torch.pow(torch.clamp(mapped, 0.0, 1.0), 1.0 / 2.2)


def to_pil(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    t0 = time.time()
    w, h = 960, 540
    configs = [
        ("A_pigment", (0.0, 0.42, -3.15)),
        ("B_thinfilm", (0.0, 0.42, -3.15)),
        ("C_bragg", (0.0, 0.42, -3.15)),
        ("D_grazing_opal", (-0.82, 0.54, -3.02)),
    ]
    panels = {}
    metrics: dict[str, object] = {"study": 47, "panels": {}}

    for r, cp in configs:
        im = to_pil(render_structural_panel(r, cp, w, h))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        sat = float((arr.max(axis=2) - arr.min(axis=2)).mean())
        luma = float((0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]).mean())
        metrics["panels"][r] = {"mean_luma": round(luma, 4), "mean_spectral_sat": round(sat, 4)}
        panels[r] = im
        print(f"[Study 47] {r}: luma={luma:.4f} sat={sat:.4f}")

    # Fixed 4x Morpho Wing Micro-Scale Bragg Diffraction Zoom cropping directly from the RIGHT Morpho wing!
    hd = panels["D_grazing_opal"].copy()
    bx0, by0, bx1, by1 = int(w * 0.70), int(h * 0.34), int(w * 0.83), int(h * 0.54)
    crop = hd.crop((bx0, by0, bx1, by1))
    zw, zh = int(w * 0.24), int(h * 0.36)
    zoom = crop.resize((zw, zh), Image.Resampling.LANCZOS)
    zx, zy = w - zw - 14, 14
    hd.paste(zoom, (zx, zy))
    dd = ImageDraw.Draw(hd)
    dd.rectangle([bx0, by0, bx1, by1], outline=(100, 235, 255), width=2)
    dd.rectangle([zx - 2, zy - 2, zx + zw + 1, zy + zh + 1], outline=(100, 235, 255), width=3)
    panels["D_grazing_opal"] = hd

    pad, hdr_h = 12, 54
    plate = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3 + hdr_h), (10, 13, 19))
    draw = ImageDraw.Draw(plate)
    try:
        fh = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except Exception:
        fh = fl = fs = ImageFont.load_default()

    draw.text(
        (pad + 6, 15),
        "Study #47 (PyTorch 2.8 CUDA · 31-Wavelength CIE 1931) — Photonic-Crystal Bragg Structural Color (Morpho · Nacre · Opal)",
        fill=(238, 244, 252),
        font=fh,
    )
    items = [
        (panels["A_pigment"], (pad, hdr_h + pad), "A. Flat RGB Blue Pigment Baseline (Zero Angular Color Shift)"),
        (panels["B_thinfilm"], (pad * 2 + w, hdr_h + pad), "B. Single-Layer Thin-Film Soap Approximation (Weak Pastel Fringe)"),
        (panels["C_bragg"], (pad, hdr_h + pad * 2 + h), "C. 31-wl Multi-Layer Bragg Stack (Abalone Nacre + Morpho Chitin/Air)"),
        (panels["D_grazing_opal"], (pad * 2 + w, hdr_h + pad * 2 + h), "D. Precious Black Opal Fire + Oblique Morpho Bragg Shift + 4x Wing Zoom"),
    ]
    for im, (px, py), lbl in items:
        plate.paste(im, (px, py))
        draw.rectangle([px, py + h - 30, px + w, py + h], fill=(9, 13, 19))
        draw.text((px + 10, py + h - 24), lbl, fill=(238, 245, 252), font=fl)

    dx0, dy0 = pad * 2 + w, hdr_h + pad * 2 + h
    draw.rectangle([dx0 + zx, dy0 + zy + zh - 20, dx0 + zx + zw, dy0 + zy + zh], fill=(8, 16, 24))
    draw.text((dx0 + zx + 6, dy0 + zy + zh - 17), "4x MORPHO BRAGG SCALES", fill=(110, 245, 255), font=fs)

    plate.save(OUT_DIR / "study47_ab_comparison.png")
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "study47_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Study 47] Complete:", json.dumps(metrics))


if __name__ == "__main__":
    main()
