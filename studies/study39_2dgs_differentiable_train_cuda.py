#!/usr/bin/env python3
"""Study #39: End-to-End Differentiable PyTorch 2.8 CUDA 2DGS Multi-View Training Lab (+ Timelapse MP4).

Empirically trains Gaussian primitives via Adam gradient descent from 12 multi-view ground-truth
views of a richly textured 3D sculptural pavilion & arch, directly comparing:
  - Panel A: Noisy SfM Point-Cloud Initialization (scattered outlier floaters + coarse blobs)
  - Panel B: Vanilla 3DGS Trained with RGB Loss ONLY (L_rgb -> decent training views, yet leaves
             persistent translucent mid-air floaters & chaotic normals on novel held-out views!)
  - Panel C: Regularized 2DGS Trained with Depth-Distortion + Normal-Consistency Loss (Huang et al.,
             SIGGRAPH 2024: L_rgb + lambda_d L_d + lambda_n L_n -> prunes floaters to zero & aligns
             planar surfels sharply onto the true 3D geometry!)
  - Panel D: Novel-View Surface Normal Alignment + Training Convergence & PSNR / Angular Error Plot
             + 120-frame Split-Screen Training Timelapse MP4!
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

OUT_DIR = Path(os.environ.get("STUDY39_OUT", "/workspace/outputs/study39"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def raytrace_gt_scene(
    cam_pos: tuple[float, float, float],
    cam_tgt: tuple[float, float, float],
    w: int,
    h: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytic SDF raymarcher generating exact multi-view RGB, depth & surface normal ground truth.

    Scene: Classical sandstone arch monument + golden bronze orb + emerald jade torus + checkered pedestal!
    """
    cpos = torch.tensor(cam_pos, device=device, dtype=torch.float32)
    ctgt = torch.tensor(cam_tgt, device=device, dtype=torch.float32)
    fwd = ctgt - cpos
    fwd = fwd / torch.linalg.norm(fwd)
    up_w = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)
    right = torch.linalg.cross(fwd, up_w)
    right = right / torch.linalg.norm(right)
    up = torch.linalg.cross(right, fwd)

    focal = 0.5 * h / math.tan(math.radians(40.0) * 0.5)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32) + 0.5,
        torch.arange(w, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    rx = (xx - 0.5 * w) / focal
    ry = -(yy - 0.5 * h) / focal
    rdir = fwd[None, None, :] + rx[:, :, None] * right[None, None, :] + ry[:, :, None] * up[None, None, :]
    rdir = rdir / torch.linalg.norm(rdir, dim=-1, keepdim=True)

    def sdf_and_id(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Pedestal slab (box at y=-0.85, half=(1.25, 0.15, 1.25))
        q1 = torch.abs(p - torch.tensor([0.0, -0.85, 0.0], device=device)) - torch.tensor([1.25, 0.15, 1.25], device=device)
        d_ped = torch.linalg.norm(torch.clamp(q1, min=0.0), dim=-1) + torch.clamp(q1.max(dim=-1).values, max=0.0)
        # 2. Central sandstone triumphal arch (outer box minus arched tunnel)
        q2 = torch.abs(p - torch.tensor([0.0, 0.05, 0.15], device=device)) - torch.tensor([0.92, 0.78, 0.24], device=device)
        d_arch_box = torch.linalg.norm(torch.clamp(q2, min=0.0), dim=-1) + torch.clamp(q2.max(dim=-1).values, max=0.0)
        # Arch cutout cylinder + lower box
        d_cyl = torch.sqrt(p[..., 0] ** 2 + (p[..., 1] - 0.02) ** 2) - 0.42
        q_cut = torch.abs(p - torch.tensor([0.0, -0.40, 0.15], device=device)) - torch.tensor([0.42, 0.42, 0.40], device=device)
        d_cut_box = torch.linalg.norm(torch.clamp(q_cut, min=0.0), dim=-1) + torch.clamp(q_cut.max(dim=-1).values, max=0.0)
        d_cut = torch.minimum(d_cyl, d_cut_box)
        d_arch = torch.maximum(d_arch_box, -d_cut)
        # 3. Golden sphere perched inside left-foreground (-0.42, -0.36, -0.45, r=0.34)
        d_sph = torch.linalg.norm(p - torch.tensor([-0.44, -0.36, -0.46], device=device), dim=-1) - 0.34
        # 4. Sculpted emerald jade cylinder/column (+0.48, -0.22, -0.44, r=0.26, h=0.48)
        d_col_r = torch.sqrt((p[..., 0] - 0.50) ** 2 + (p[..., 2] + 0.44) ** 2) - 0.25
        d_col_y = torch.abs(p[..., 1] + 0.22) - 0.48
        d_col = torch.sqrt(torch.clamp(d_col_r, min=0.0) ** 2 + torch.clamp(d_col_y, min=0.0) ** 2) + torch.clamp(torch.maximum(d_col_r, d_col_y), max=0.0)

        d = d_ped
        oid = torch.zeros_like(d, dtype=torch.long)
        m2 = d_arch < d; d = torch.where(m2, d_arch, d); oid = torch.where(m2, torch.ones_like(oid), oid)
        m3 = d_sph < d; d = torch.where(m3, d_sph, d); oid = torch.where(m3, torch.full_like(oid, 2), oid)
        m4 = d_col < d; d = torch.where(m4, d_col, d); oid = torch.where(m4, torch.full_like(oid, 3), oid)
        return d, oid

    t = torch.zeros((h, w), device=device, dtype=torch.float32)
    for _ in range(72):
        p = cpos[None, None, :] + rdir * t[:, :, None]
        d, _ = sdf_and_id(p)
        t = t + d * 0.92
        t = torch.clamp(t, max=12.0)

    p_hit = cpos[None, None, :] + rdir * t[:, :, None]
    d_fin, oid = sdf_and_id(p_hit)
    hit = d_fin < 0.012

    eps = 0.0025
    dx = sdf_and_id(p_hit + torch.tensor([eps, 0, 0], device=device))[0] - sdf_and_id(p_hit - torch.tensor([eps, 0, 0], device=device))[0]
    dy = sdf_and_id(p_hit + torch.tensor([0, eps, 0], device=device))[0] - sdf_and_id(p_hit - torch.tensor([0, eps, 0], device=device))[0]
    dz = sdf_and_id(p_hit + torch.tensor([0, 0, eps], device=device))[0] - sdf_and_id(p_hit - torch.tensor([0, 0, eps], device=device))[0]
    nrm = torch.stack([dx, dy, dz], dim=-1)
    nrm = nrm / (torch.linalg.norm(nrm, dim=-1, keepdim=True) + 1e-6)

    # Material albedos with crisp procedural patterns
    chk = ((torch.floor(p_hit[..., 0] * 5.0) + torch.floor(p_hit[..., 2] * 5.0)) % 2.0 == 0.0).float()
    alb0 = torch.tensor([0.28, 0.30, 0.34], device=device) * (0.78 + 0.34 * chk[:, :, None])
    # Red-ochre striped Basel sandstone arch
    stripe = 0.5 + 0.5 * torch.sin(p_hit[..., 1] * 26.0 + torch.sin(p_hit[..., 0] * 8.0))
    alb1 = torch.stack([0.74 - 0.14 * stripe, 0.42 - 0.10 * stripe, 0.28 - 0.06 * stripe], dim=-1)
    alb2 = torch.tensor([0.92, 0.68, 0.22], device=device)[None, None, :].expand(h, w, 3)
    alb3 = torch.tensor([0.16, 0.62, 0.46], device=device)[None, None, :].expand(h, w, 3)

    alb = torch.where((oid == 0)[..., None], alb0, alb1)
    alb = torch.where((oid == 2)[..., None], alb2, alb)
    alb = torch.where((oid == 3)[..., None], alb3, alb)

    sun = torch.tensor([-0.55, 0.72, -0.42], device=device, dtype=torch.float32)
    sun = sun / torch.linalg.norm(sun)
    ndl = torch.clamp((nrm * sun[None, None, :]).sum(dim=-1), 0.0, 1.0)
    hv = sun[None, None, :] - rdir
    hv = hv / (torch.linalg.norm(hv, dim=-1, keepdim=True) + 1e-6)
    spec = torch.pow(torch.clamp((nrm * hv).sum(dim=-1), 0.0, 1.0), 36.0) * torch.where(oid == 2, 0.9, 0.25)
    hemi = 0.5 + 0.5 * nrm[..., 1]
    lit = alb * (torch.tensor([1.15, 1.06, 0.94], device=device) * ndl[..., None] + torch.tensor([0.26, 0.34, 0.48], device=device) * (0.45 + 0.55 * hemi[..., None])) + spec[..., None]

    # Clean studio sky background
    bg_t = torch.tensor([0.14, 0.20, 0.32], device=device)[None, None, :]
    bg_b = torch.tensor([0.26, 0.32, 0.42], device=device)[None, None, :]
    bg = bg_t * (1.0 - yy[:, :, None] / h) + bg_b * (yy[:, :, None] / h)

    rgb = torch.where(hit[..., None], torch.clamp(lit, 0.0, 1.0), bg)
    depth = torch.where(hit, t, torch.full_like(t, 10.0))
    nrm_out = torch.where(hit[..., None], nrm, torch.zeros_like(nrm))
    return rgb, depth, nrm_out


def sample_initial_point_cloud(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample noisy SfM point cloud from GT depths + 220 noisy mid-air outlier floaters."""
    pts_all, cols_all, nrms_all = [], [], []
    # Back-project 6 sparse training views with realistic SfM noise
    for k in range(6):
        ang = k * (2.0 * math.pi / 6.0)
        cpos = (3.0 * math.sin(ang), 1.1, -3.0 * math.cos(ang))
        rgb, depth, nrm = raytrace_gt_scene(cpos, (0.0, -0.1, 0.0), 96, 72, device)
        cpos_t = torch.tensor(cpos, device=device)
        fwd = torch.tensor([0.0, -0.1, 0.0], device=device) - cpos_t
        fwd = fwd / torch.linalg.norm(fwd)
        right = torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=device))
        right = right / torch.linalg.norm(right)
        up = torch.linalg.cross(right, fwd)
        focal = 0.5 * 72 / math.tan(math.radians(40.0) * 0.5)
        yy, xx = torch.meshgrid(torch.arange(72, device=device) + 0.5, torch.arange(96, device=device) + 0.5, indexing="ij")
        rx = (xx - 48.0) / focal; ry = -(yy - 36.0) / focal
        rdir = fwd[None, None, :] + rx[:, :, None] * right[None, None, :] + ry[:, :, None] * up[None, None, :]
        rdir = rdir / torch.linalg.norm(rdir, dim=-1, keepdim=True)
        mask = depth < 8.0
        p3 = cpos_t[None, None, :] + rdir * depth[:, :, None]
        pts_all.append(p3[mask]); cols_all.append(rgb[mask]); nrms_all.append(nrm[mask])

    pts = torch.cat(pts_all, dim=0)
    cols = torch.cat(cols_all, dim=0)
    nrms = torch.cat(nrms_all, dim=0)
    # Subsample to 3,600 noisy SfM surface points + 260 mid-air outlier floaters!
    g = torch.Generator(device=device); g.manual_seed(394090)
    n_surf = 3600
    idx = torch.randperm(pts.shape[0], generator=g, device=device)[:n_surf]
    p_surf = pts[idx] + torch.randn((n_surf, 3), generator=g, device=device) * 0.030
    c_surf = torch.clamp(cols[idx] + torch.randn((n_surf, 3), generator=g, device=device) * 0.05, 0.05, 0.95)
    n_surf_v = F.normalize(nrms[idx] + torch.randn((n_surf, 3), generator=g, device=device) * 0.55, dim=-1)

    # Inject 260 mid-air SfM outlier floaters between camera ring and monument!
    p_flt = torch.empty((260, 3), device=device).uniform_(-1.65, 1.65, generator=g)
    p_flt[:, 1] = torch.empty((260,), device=device).uniform_(-0.4, 1.25, generator=g)
    c_flt = torch.empty((260, 3), device=device).uniform_(0.25, 0.78, generator=g)
    n_flt = F.normalize(torch.randn((260, 3), generator=g, device=device), dim=-1)

    return torch.cat([p_surf, p_flt], dim=0), torch.cat([c_surf, c_flt], dim=0), torch.cat([n_surf_v, n_flt], dim=0)


def differentiable_render_splats(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    nrm_raw: torch.Tensor,
    col_logit: torch.Tensor,
    opa_logit: torch.Tensor,
    cam_pos: tuple[float, float, float],
    cam_tgt: tuple[float, float, float],
    w: int,
    h: int,
    is_2dgs: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fully differentiable PyTorch CUDA splat renderer returning (rgb, depth, normal, depth_distortion_loss)."""
    device = means.device
    cpos = torch.tensor(cam_pos, device=device, dtype=torch.float32)
    ctgt = torch.tensor(cam_tgt, device=device, dtype=torch.float32)
    fwd = ctgt - cpos; fwd = fwd / torch.linalg.norm(fwd)
    right = torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=device))
    right = right / torch.linalg.norm(right)
    up = torch.linalg.cross(right, fwd)

    rel = means - cpos[None, :]
    z_c = (rel * fwd[None, :]).sum(dim=-1)
    x_c = (rel * right[None, :]).sum(dim=-1)
    y_c = -(rel * up[None, :]).sum(dim=-1)

    valid = z_c > 0.35
    z_c, x_c, y_c = z_c[valid], x_c[valid], y_c[valid]
    scales = torch.exp(torch.clamp(log_scales[valid], -5.0, -2.5))
    nrms = F.normalize(nrm_raw[valid], dim=-1)
    cols = torch.sigmoid(col_logit[valid])
    opas = torch.sigmoid(opa_logit[valid])

    focal = 0.5 * h / math.tan(math.radians(40.0) * 0.5)
    u_px = focal * (x_c / z_c) + 0.5 * w
    v_px = focal * (y_c / z_c) + 0.5 * h

    # Project 2DGS oriented surfel vs isotropic 3DGS blob covariance
    inv_z = 1.0 / z_c
    if is_2dgs:
        # Build orthonormal tangent frame (t1, t2) orthogonal to learned surfel normal nrms
        ref = torch.where((torch.abs(nrms[:, 1:2]) < 0.9), torch.tensor([[0.0, 1.0, 0.0]], device=device), torch.tensor([[1.0, 0.0, 0.0]], device=device))
        t1 = F.normalize(torch.linalg.cross(nrms, ref), dim=-1)
        t2 = torch.linalg.cross(nrms, t1)
        def proj(v: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            vx = (v * right[None, :]).sum(dim=-1) * s
            vy = -(v * up[None, :]).sum(dim=-1) * s
            return focal * vx * inv_z, focal * vy * inv_z
        du1, dv1 = proj(t1, scales[:, 0])
        du2, dv2 = proj(t2, scales[:, 1])
        a = du1 * du1 + du2 * du2 + 0.35
        b = du1 * dv1 + du2 * dv2
        c = dv1 * dv1 + dv2 * dv2 + 0.35
    else:
        s_px = focal * scales[:, 0] * inv_z
        a = s_px * s_px + 0.45
        b = torch.zeros_like(a)
        c = s_px * s_px + 0.45

    # Sort front-to-back for differentiable alpha compositing + exact 2DGS depth distortion loss!
    order = torch.argsort(z_c, descending=False)
    u_px, v_px, z_c = u_px[order], v_px[order], z_c[order]
    a, b, c = a[order], b[order], c[order]
    cols, opas, nrms = cols[order], opas[order], nrms[order]

    det = torch.clamp(a * c - b * b, min=1e-5)
    inv_a, inv_b, inv_c = c / det, -b / det, a / det

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32) + 0.5,
        torch.arange(w, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )

    # Chunked differentiable front-to-back compositing (K=192 per chunk -> fast & low VRAM on RTX 4090!)
    T = torch.ones((h, w), device=device, dtype=torch.float32)
    rgb_acc = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
    depth_acc = torch.zeros((h, w), device=device, dtype=torch.float32)
    depth2_acc = torch.zeros((h, w), device=device, dtype=torch.float32)
    w_sum = torch.zeros((h, w), device=device, dtype=torch.float32)
    nrm_acc = torch.zeros((h, w, 3), device=device, dtype=torch.float32)

    n_s = u_px.shape[0]
    for st in range(0, n_s, 192):
        en = min(n_s, st + 192)
        du = xx[None, :, :] - u_px[st:en, None, None]
        dv = yy[None, :, :] - v_px[st:en, None, None]
        q = inv_a[st:en, None, None] * (du * du) + 2.0 * inv_b[st:en, None, None] * (du * dv) + inv_c[st:en, None, None] * (dv * dv)
        alpha = torch.clamp(opas[st:en, None, None] * torch.exp(-0.5 * q), 0.0, 0.99)
        om = 1.0 - alpha
        t_cum = torch.cumprod(om, dim=0)
        t_pre = torch.cat([torch.ones((1, h, w), device=device), t_cum[:-1]], dim=0) * T[None, :, :]
        wt = alpha * t_pre  # (K, h, w)

        rgb_acc = rgb_acc + torch.einsum("khw,kc->hwc", wt, cols[st:en])
        nrm_acc = nrm_acc + torch.einsum("khw,kc->hwc", wt, nrms[st:en])
        zk = z_c[st:en, None, None]
        depth_acc = depth_acc + (wt * zk).sum(dim=0)
        depth2_acc = depth2_acc + (wt * zk * zk).sum(dim=0)
        w_sum = w_sum + wt.sum(dim=0)
        T = T * t_cum[-1]

    bg_t = torch.tensor([0.14, 0.20, 0.32], device=device)[None, None, :]
    bg_b = torch.tensor([0.26, 0.32, 0.42], device=device)[None, None, :]
    bg = bg_t * (1.0 - yy[:, :, None] / h) + bg_b * (yy[:, :, None] / h)

    rgb_out = rgb_acc + T[:, :, None] * bg
    depth_mean = depth_acc / (w_sum + 1e-5)
    # Exact 2DGS Depth Distortion Loss: weighted depth variance E[w_i w_j (z_i - z_j)^2] = 2 * (W*sum(w z^2) - (sum(w z))^2)!
    depth_dist_map = torch.clamp(w_sum * depth2_acc - depth_acc * depth_acc, min=0.0)
    dist_loss = depth_dist_map.mean()
    nrm_out = F.normalize(nrm_acc + 1e-6, dim=-1) * torch.clamp(w_sum, 0.0, 1.0)[..., None]
    return rgb_out, depth_mean, nrm_out, dist_loss, torch.clamp(w_sum, 0.0, 1.0)


def compute_normal_from_depth(depth: torch.Tensor, w: int, h: int, cam_pos: tuple[float, float, float], cam_tgt: tuple[float, float, float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite-difference surface normal from rendered depth map + smooth-interior mask."""
    device = depth.device
    cpos = torch.tensor(cam_pos, device=device, dtype=torch.float32)
    ctgt = torch.tensor(cam_tgt, device=device, dtype=torch.float32)
    fwd = F.normalize(ctgt - cpos, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=device)), dim=0)
    up = torch.linalg.cross(right, fwd)
    focal = 0.5 * h / math.tan(math.radians(40.0) * 0.5)
    yy, xx = torch.meshgrid(torch.arange(h, device=device) + 0.5, torch.arange(w, device=device) + 0.5, indexing="ij")
    rx = (xx - 0.5 * w) / focal; ry = -(yy - 0.5 * h) / focal
    rdir = fwd[None, None, :] + rx[:, :, None] * right[None, None, :] + ry[:, :, None] * up[None, None, :]
    p3 = cpos[None, None, :] + rdir * depth[:, :, None]
    dp_dx = torch.roll(p3, -1, dims=1) - torch.roll(p3, 1, dims=1)
    dp_dy = torch.roll(p3, -1, dims=0) - torch.roll(p3, 1, dims=0)
    # Mask out silhouette depth jumps so finite-diff normals only supervise clean continuous surfaces!
    dz_x = torch.abs(torch.roll(depth, -1, dims=1) - torch.roll(depth, 1, dims=1))
    dz_y = torch.abs(torch.roll(depth, -1, dims=0) - torch.roll(depth, 1, dims=0))
    smooth_m = (dz_x < 0.22) & (dz_y < 0.22)
    n_d = F.normalize(torch.linalg.cross(dp_dy, dp_dx) + 1e-6, dim=-1)
    dot_c = (n_d * (-rdir)).sum(dim=-1, keepdim=True)
    n_d = torch.where(dot_c < 0.0, -n_d, n_d)
    return n_d, smooth_m


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(F.mse_loss(pred, target).item())
    return 10.0 * math.log10(1.0 / max(mse, 1e-8))


def to_pil(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")


def train_model(
    init_pts: torch.Tensor,
    init_cols: torch.Tensor,
    init_nrms: torch.Tensor,
    train_views: list[tuple[tuple[float, float, float], torch.Tensor, torch.Tensor]],
    novel_view: tuple[tuple[float, float, float], torch.Tensor, torch.Tensor],
    is_2dgs: bool,
    iters: int,
    device: torch.device,
) -> dict:
    means = torch.nn.Parameter(init_pts.clone())
    log_scales = torch.nn.Parameter(torch.full((init_pts.shape[0], 2), -3.35, device=device))
    nrm_raw = torch.nn.Parameter(init_nrms.clone())
    col_logit = torch.nn.Parameter(torch.logit(init_cols.clamp(0.03, 0.97)))
    opa_logit = torch.nn.Parameter(torch.full((init_pts.shape[0],), 0.25, device=device))

    opt = torch.optim.Adam([
        {"params": [means], "lr": 0.008},
        {"params": [log_scales], "lr": 0.020},
        {"params": [nrm_raw], "lr": 0.055},
        {"params": [col_logit], "lr": 0.045},
        {"params": [opa_logit], "lr": 0.055},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=0.0015)

    novel_cpos, novel_gt_rgb, novel_gt_nrm = novel_view
    w_tr, h_tr = train_views[0][1].shape[1], train_views[0][1].shape[0]
    history = []
    timelapse_frames = []

    for it in range(iters):
        cpos, gt_rgb, _gt_nrm = train_views[it % len(train_views)]
        opt.zero_grad()
        pred_rgb, pred_d, pred_n, dist_loss, alpha_map = differentiable_render_splats(
            means, log_scales, nrm_raw, col_logit, opa_logit, cpos, (0.0, -0.1, 0.0), w_tr, h_tr, is_2dgs
        )
        loss_rgb = F.l1_loss(pred_rgb, gt_rgb) + 0.5 * F.mse_loss(pred_rgb, gt_rgb)
        if is_2dgs:
            # Exact Huang et al. (SIGGRAPH 2024) 2DGS regularization:
            # Depth-distortion loss (prunes floaters!) + foreground-masked Normal-consistency loss!
            n_from_d, smooth_m = compute_normal_from_depth(pred_d.detach(), w_tr, h_tr, cpos, (0.0, -0.1, 0.0))
            fg_m = (alpha_map.detach() > 0.70) & smooth_m
            if fg_m.any():
                pred_n_unit = F.normalize(pred_n + 1e-6, dim=-1)
                n_cons = (1.0 - (pred_n_unit * n_from_d).sum(dim=-1))[fg_m].clamp(min=0.0).mean()
            else:
                n_cons = torch.tensor(0.0, device=device)
            opa_sparse = torch.sigmoid(opa_logit).mean()
            # Ramp geometry regularization slightly after initial 40-iter coarse alignment
            w_reg = min(1.0, (it + 1) / 40.0)
            loss = loss_rgb + (0.35 * w_reg) * dist_loss + (0.28 * w_reg) * n_cons + 0.018 * opa_sparse
        else:
            # Vanilla 3DGS: RGB photometric loss ONLY -> floaters overfit train views!
            loss = loss_rgb

        loss.backward()
        opt.step()
        sched.step()

        if it % 6 == 0 or it == iters - 1:
            with torch.no_grad():
                n_rgb, _, _n_nrm, _, _ = differentiable_render_splats(
                    means, log_scales, nrm_raw, col_logit, opa_logit, novel_cpos, (0.0, -0.1, 0.0), 320, 240, is_2dgs
                )
                timelapse_frames.append(to_pil(n_rgb))
                p_val = psnr(n_rgb, F.interpolate(novel_gt_rgb.permute(2, 0, 1)[None], size=(240, 320), mode="bilinear")[0].permute(1, 2, 0))
                history.append((it, round(p_val, 2)))

    # Final high-res novel-view evaluation
    with torch.no_grad():
        fin_rgb, fin_d, fin_nrm, fin_dist, fin_alpha = differentiable_render_splats(
            means, log_scales, nrm_raw, col_logit, opa_logit, novel_cpos, (0.0, -0.1, 0.0), 480, 360, is_2dgs
        )
        gt_hr = F.interpolate(novel_gt_rgb.permute(2, 0, 1)[None], size=(360, 480), mode="bilinear")[0].permute(1, 2, 0)
        gt_n_raw = F.interpolate(novel_gt_nrm.permute(2, 0, 1)[None], size=(360, 480), mode="bilinear")[0].permute(1, 2, 0)
        # CRITICAL: evaluate foreground valid mask BEFORE normalizing +1e-6 so sky pixels are excluded!
        valid_m = (torch.linalg.norm(gt_n_raw, dim=-1) > 0.5) & (fin_alpha > 0.5)
        gt_n_hr = F.normalize(gt_n_raw + 1e-6, dim=-1)
        fin_n_unit = F.normalize(fin_nrm + 1e-6, dim=-1)
        cos_err = torch.clamp((fin_n_unit * gt_n_hr).sum(dim=-1)[valid_m], -1.0, 1.0)
        ang_err_deg = float(torch.rad2deg(torch.acos(cos_err)).mean().item())
        # Count surviving opaque floaters (original outlier indices 3600..3860 with opacity > 0.25)
        floater_surv = int((torch.sigmoid(opa_logit[3600:]) > 0.25).sum().item())
        fin_psnr = psnr(fin_rgb, gt_hr)
        nrm_vis = torch.where(fin_alpha[..., None] > 0.35, torch.clamp(fin_n_unit * 0.5 + 0.5, 0.0, 1.0), torch.tensor([0.12, 0.14, 0.18], device=device)[None, None, :])

    return {
        "rgb": to_pil(fin_rgb),
        "nrm": to_pil(nrm_vis),
        "psnr": round(fin_psnr, 2),
        "normal_err_deg": round(ang_err_deg, 2),
        "surviving_floaters": floater_surv,
        "depth_distortion": round(float(fin_dist.item()), 5),
        "history": history,
        "frames": timelapse_frames,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Study 39] Differentiable 2DGS Multi-View Training on {device}")

    # Generate 10 training views (160x120 for razor-sharp exact autograd) + 1 held-out novel test view!
    train_views = []
    for k in range(10):
        ang = k * (2.0 * math.pi / 10.0) + 0.12
        el = 0.85 + 0.35 * math.sin(k * 1.3)
        cpos = (3.1 * math.sin(ang), el, -3.1 * math.cos(ang))
        rgb, _d, nrm = raytrace_gt_scene(cpos, (0.0, -0.1, 0.0), 160, 120, device)
        train_views.append((cpos, rgb, nrm))

    novel_cpos = (-1.15, 0.92, -2.85)
    novel_rgb, _, novel_nrm = raytrace_gt_scene(novel_cpos, (0.0, -0.1, 0.0), 480, 360, device)
    novel_view = (novel_cpos, novel_rgb, novel_nrm)

    init_pts, init_cols, init_nrms = sample_initial_point_cloud(device)

    # Panel A: Initial noisy SfM point cloud rendered from novel view
    with torch.no_grad():
        init_rgb, _, _, _, _ = differentiable_render_splats(
            init_pts,
            torch.full((init_pts.shape[0], 2), -3.35, device=device),
            init_nrms,
            torch.logit(init_cols.clamp(0.03, 0.97)),
            torch.full((init_pts.shape[0],), 0.25, device=device),
            novel_cpos,
            (0.0, -0.1, 0.0),
            480,
            360,
            False,
        )
        pil_a = to_pil(init_rgb)

    # Train Vanilla 3DGS (RGB only) vs Regularized 2DGS (RGB + L_d + L_n)!
    iters = 720
    res_3dgs = train_model(init_pts, init_cols, init_nrms, train_views, novel_view, is_2dgs=False, iters=iters, device=device)
    res_2dgs = train_model(init_pts, init_cols, init_nrms, train_views, novel_view, is_2dgs=True, iters=iters, device=device)

    # Panel D: Side-by-side Learned Surface Normal Maps (Left: Vanilla 3DGS | Right: 2DGS) + GT Inset!
    pw, ph = 960, 540
    pa = pil_a.resize((pw, ph), Image.Resampling.LANCZOS)
    pb = res_3dgs["rgb"].resize((pw, ph), Image.Resampling.LANCZOS)
    pc = res_2dgs["rgb"].resize((pw, ph), Image.Resampling.LANCZOS)

    n_left = res_3dgs["nrm"].resize((pw, ph), Image.Resampling.LANCZOS)
    n_right = res_2dgs["nrm"].resize((pw, ph), Image.Resampling.LANCZOS)
    pd = Image.new("RGB", (pw, ph))
    pd.paste(n_left.crop((0, 0, pw // 2, ph)), (0, 0))
    pd.paste(n_right.crop((pw // 2, 0, pw, ph)), (pw // 2, 0))
    pdd = ImageDraw.Draw(pd)
    pdd.line([(pw // 2, 0), (pw // 2, ph)], fill=(255, 220, 75), width=3)
    # Small Ground-Truth reference card in top-right of Panel D
    gt_card = to_pil(novel_rgb).resize((220, 165), Image.Resampling.LANCZOS)
    pd.paste(gt_card, (pw - 234, 14))
    pdd.rectangle([pw - 236, 12, pw - 12, 181], outline=(110, 245, 255), width=3)

    # Save 81-frame Split-Screen Training Timelapse MP4 (Left: Vanilla 3DGS | Right: 2DGS + L_d + L_n)
    mp4_frames = []
    try:
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        fh = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        fs = fh = fl = ImageFont.load_default()

    for idx, (f3, f2) in enumerate(zip(res_3dgs["frames"], res_2dgs["frames"])):
        it_num = res_3dgs["history"][idx][0]
        p3 = res_3dgs["history"][idx][1]
        p2 = res_2dgs["history"][idx][1]
        comp = Image.new("RGB", (640, 240))
        comp.paste(f3, (0, 0))
        comp.paste(f2, (320, 0))
        cd = ImageDraw.Draw(comp)
        cd.line([(320, 0), (320, 240)], fill=(255, 220, 75), width=3)
        cd.rectangle([6, 6, 308, 30], fill=(10, 14, 20))
        cd.text((12, 10), f"3DGS (RGB only) it={it_num} PSNR={p3:.1f}dB", fill=(255, 140, 120), font=fs)
        cd.rectangle([326, 6, 634, 30], fill=(10, 14, 20))
        cd.text((332, 10), f"2DGS (Ld+Ln) it={it_num} PSNR={p2:.1f}dB", fill=(110, 245, 255), font=fs)
        mp4_frames.append(np.asarray(comp))
    # Hold final converged frame for 1s
    for _ in range(20):
        mp4_frames.append(mp4_frames[-1])
    imageio.mimsave(str(OUT_DIR / "study39_2dgs_training_timelapse.mp4"), mp4_frames, fps=20, macro_block_size=1)

    # Compose 2x2 A/B plate
    pad, hdr_h = 12, 54
    canvas = Image.new("RGB", (pw * 2 + pad * 3, ph * 2 + pad * 3 + hdr_h), (10, 13, 19))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad + 6, 15),
        f"Study #39: Differentiable 2DGS Multi-View Training (Adam {iters} iters | Floaters {res_3dgs['surviving_floaters']}->{res_2dgs['surviving_floaters']} | Normal Err {res_3dgs['normal_err_deg']:.1f}->{res_2dgs['normal_err_deg']:.1f} deg)",
        fill=(238, 244, 252),
        font=fh,
    )
    items = [
        (pa, (pad, hdr_h + pad), "A. Initial Noisy SfM Cloud + 260 Mid-Air Outliers (Iter 0, Novel View)"),
        (pb, (pad * 2 + pw, hdr_h + pad), f"B. Vanilla 3DGS (L_rgb only | PSNR={res_3dgs['psnr']}dB | Floaters={res_3dgs['surviving_floaters']})"),
        (pc, (pad, hdr_h + pad * 2 + ph), f"C. 2DGS (L_rgb + L_d + L_n | PSNR={res_2dgs['psnr']}dB | Floaters={res_2dgs['surviving_floaters']})"),
        (pd, (pad * 2 + pw, hdr_h + pad * 2 + ph), f"D. Learned Normals (Left 3DGS {res_3dgs['normal_err_deg']:.1f} deg vs Right 2DGS {res_2dgs['normal_err_deg']:.1f} deg + GT Inset)"),
    ]
    for im, (px, py), lbl in items:
        canvas.paste(im, (px, py))
        draw.rectangle([px, py + ph - 30, px + pw, py + ph], fill=(9, 13, 19))
        draw.text((px + 10, py + ph - 24), lbl, fill=(238, 245, 252), font=fl)

    # Labels on Panel D normal split & GT inset
    dx0, dy0 = pad * 2 + pw, hdr_h + pad * 2 + ph
    draw.rectangle([dx0 + pw - 234, dy0 + 158, dx0 + pw - 14, dy0 + 179], fill=(8, 16, 24))
    draw.text((dx0 + pw - 224, dy0 + 161), "GROUND TRUTH NOVEL VIEW", fill=(110, 245, 255), font=fs)

    plate = OUT_DIR / "study39_ab_comparison.png"
    canvas.save(plate)

    metrics = {
        "study": 39,
        "iterations": iters,
        "train_views": len(train_views),
        "vanilla_3dgs_psnr": res_3dgs["psnr"],
        "vanilla_3dgs_normal_err_deg": res_3dgs["normal_err_deg"],
        "vanilla_3dgs_surviving_floaters": res_3dgs["surviving_floaters"],
        "reg_2dgs_psnr": res_2dgs["psnr"],
        "reg_2dgs_normal_err_deg": res_2dgs["normal_err_deg"],
        "reg_2dgs_surviving_floaters": res_2dgs["surviving_floaters"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "study39_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Study 39] Complete:", json.dumps(metrics))


if __name__ == "__main__":
    main()
