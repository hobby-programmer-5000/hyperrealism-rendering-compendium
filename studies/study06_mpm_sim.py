#!/usr/bin/env python3
"""
Hyperrealism Study #06 (cm-m Fluid Dynamics + OptiX Path Tracing) — Part 1:
3D MLS-MPM (Hu et al. 2018) Liquid Crown Splash Simulator in Taichi CUDA
  - 160,000 3D Lagrangian fluid particles (pool + falling sphere drop -> iconic Edgerton Milk/Wine Crown!)
  - Weakly-compressible Tait fluid stress on 96x96x96 Eulerian grid
  - Smooth anisotropic/Gaussian density splat onto 160x160x160 voxel grid
  - Watertight Marching Cubes mesh export (/workspace/studies/meshes_s06/crown_splash.obj)
"""
import math
import time
from pathlib import Path

import numpy as np
import taichi as ti
from scipy.ndimage import gaussian_filter

ti.init(arch=ti.cuda, fast_math=True)

MESH_DIR = Path("/workspace/studies/meshes_s06")
MESH_DIR.mkdir(parents=True, exist_ok=True)

# 3D MLS-MPM Parameters (CFL-Stable Harold Edgerton Milk-Drop Coronet Crown Splash!)
N_GRID = 96
DX = 1.0 / N_GRID
INV_DX = float(N_GRID)
DT = 1.0e-4
P_VOL = (DX * 0.5) ** 3
P_RHO = 1.0
P_MASS = P_VOL * P_RHO
GRAVITY = -11.5
BULK_K = 480.0
VISC = 0.025

# Build initial particle positions in NumPy (shallow pool + falling droplet!)
rng = np.random.default_rng(42)

# 1) Shallow circular liquid pool at bottom (y in [0.06, 0.135], radius 0.36)
n_pool = 140000
r_p = np.sqrt(rng.uniform(0.0, 1.0, n_pool)) * 0.36
th_p = rng.uniform(0.0, 2.0 * math.pi, n_pool)
x_pool = np.stack([
    0.5 + r_p * np.cos(th_p),
    rng.uniform(0.060, 0.132, n_pool),
    0.5 + r_p * np.sin(th_p),
], axis=1).astype(np.float32)
v_pool = np.zeros_like(x_pool)

# 2) Falling liquid sphere drop (radius 0.088 centered at (0.5, 0.235, 0.5), vy = -2.35 -> crisp coronet crown!)
n_drop_try = 65000
pts_box = rng.uniform(-1.0, 1.0, (n_drop_try, 3)).astype(np.float32)
mask_sph = np.sum(pts_box**2, axis=1) <= 1.0
pts_sph = pts_box[mask_sph][:34000]
x_drop = np.array([0.5, 0.235, 0.5], dtype=np.float32) + pts_sph * 0.088
v_drop = np.tile(np.array([0.0, -2.35, 0.0], dtype=np.float32), (len(x_drop), 1))
# Natural 14-point Rayleigh-Plateau coronet instability along rim
ang_d = np.arctan2(pts_sph[:, 2], pts_sph[:, 0])
rad_kick = 0.06 * np.sin(14.0 * ang_d) + 0.03 * np.cos(9.0 * ang_d + 0.5)
v_drop[:, 0] += rad_kick * np.cos(ang_d)
v_drop[:, 2] += rad_kick * np.sin(ang_d)

x_init = np.concatenate([x_pool, x_drop], axis=0)
v_init = np.concatenate([v_pool, v_drop], axis=0)
N_PART = len(x_init)
print(f"[MPM] Initialized {N_PART:,} 3D fluid particles ({n_pool:,} pool + {len(x_drop):,} drop)")

x_p = ti.Vector.field(3, dtype=ti.f32, shape=N_PART)
v_p = ti.Vector.field(3, dtype=ti.f32, shape=N_PART)
C_p = ti.Matrix.field(3, 3, dtype=ti.f32, shape=N_PART)
J_p = ti.field(dtype=ti.f32, shape=N_PART)

grid_v = ti.Vector.field(3, dtype=ti.f32, shape=(N_GRID, N_GRID, N_GRID))
grid_m = ti.field(dtype=ti.f32, shape=(N_GRID, N_GRID, N_GRID))

x_p.from_numpy(x_init)
v_p.from_numpy(v_init)
J_p.fill(1.0)
C_p.fill(0.0)


@ti.kernel
def substep():
    for i, j, k in grid_m:
        grid_v[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
        grid_m[i, j, k] = 0.0

    # P2G (MLS-MPM Weakly-Compressible Fluid)
    for p in x_p:
        Xp = x_p[p] * INV_DX
        base = int(Xp - 0.5)
        fx = Xp - base.cast(ti.f32)
        w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]

        # Exact Hu et al. (2018) MLS-MPM Weakly-Compressible Fluid Stress!
        # When compressed (J < 1), pressure = BULK_K * (1 - J) > 0 -> POSITIVE diagonal pushes grid nodes OUTWARD!
        j_val = ti.math.clamp(J_p[p], 0.72, 1.25)
        pressure = BULK_K * (1.0 - j_val)
        if pressure < -2.0:
            pressure = -2.0
        stress = (DT * P_VOL * 4.0 * INV_DX * INV_DX) * (
            ti.Matrix.identity(ti.f32, 3) * pressure
            - VISC * (C_p[p] + C_p[p].transpose())
        )
        affine = stress + P_MASS * C_p[p]

        for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
            offset = ti.Vector([i, j, k])
            dpos = (offset.cast(ti.f32) - fx) * DX
            weight = w[i].x * w[j].y * w[k].z
            idx = base + offset
            if 0 <= idx.x < N_GRID and 0 <= idx.y < N_GRID and 0 <= idx.z < N_GRID:
                grid_v[idx] += weight * (P_MASS * v_p[p] + affine @ dpos)
                grid_m[idx] += weight * P_MASS

    # Grid update & cylindrical shallow dish boundary
    for i, j, k in grid_m:
        m = grid_m[i, j, k]
        if m > 1e-10:
            v = grid_v[i, j, k] / m
            v.y += DT * GRAVITY
            # Floor at j=4
            if j < 5 and v.y < 0.0:
                v.y = 0.0
                v.x *= 0.94
                v.z *= 0.94
            # Cylindrical dish wall at radius 0.39
            px = (float(i) + 0.5) * DX - 0.5
            pz = (float(k) + 0.5) * DX - 0.5
            rr = ti.sqrt(px * px + pz * pz)
            if rr > 0.385:
                nx = px / rr
                nz = pz / rr
                vn = v.x * nx + v.z * nz
                if vn > 0.0:
                    v.x -= vn * nx
                    v.z -= vn * nz
            if i < 3 and v.x < 0.0:
                v.x = 0.0
            if i > N_GRID - 4 and v.x > 0.0:
                v.x = 0.0
            if k < 3 and v.z < 0.0:
                v.z = 0.0
            if k > N_GRID - 4 and v.z > 0.0:
                v.z = 0.0
            if j > N_GRID - 4 and v.y > 0.0:
                v.y = 0.0
            grid_v[i, j, k] = v

    # G2P
    for p in x_p:
        Xp = x_p[p] * INV_DX
        base = int(Xp - 0.5)
        fx = Xp - base.cast(ti.f32)
        w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]

        new_v = ti.Vector([0.0, 0.0, 0.0])
        new_C = ti.Matrix.zero(ti.f32, 3, 3)
        for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
            offset = ti.Vector([i, j, k])
            dpos = (offset.cast(ti.f32) - fx) * DX
            weight = w[i].x * w[j].y * w[k].z
            idx = base + offset
            if 0 <= idx.x < N_GRID and 0 <= idx.y < N_GRID and 0 <= idx.z < N_GRID:
                g_v = grid_v[idx]
                new_v += weight * g_v
                new_C += 4.0 * INV_DX * INV_DX * weight * g_v.outer_product(dpos)

        v_p[p] = new_v
        x_p[p] += DT * new_v
        x_p[p] = ti.math.clamp(x_p[p], 0.04, 0.96)
        J_p[p] *= 1.0 + DT * new_C.trace()
        C_p[p] = new_C


# Voxel splatting kernel for smooth fluid surface reconstruction
VRES = 160
vox = ti.field(dtype=ti.f32, shape=(VRES, VRES, VRES))


@ti.kernel
def splat_density():
    for i, j, k in vox:
        vox[i, j, k] = 0.0
    for p in x_p:
        # Map [0.1, 0.9] x [0.03, 0.55] x [0.1, 0.9] -> [0, VRES)
        u = (x_p[p].x - 0.08) / 0.84 * float(VRES - 1)
        v = (x_p[p].y - 0.03) / 0.56 * float(VRES - 1)
        w = (x_p[p].z - 0.08) / 0.84 * float(VRES - 1)
        ci, cj, ck = int(u), int(v), int(w)
        for di, dj, dk in ti.static(ti.ndrange((-2, 3), (-2, 3), (-2, 3))):
            ii, jj, kk = ci + di, cj + dj, ck + dk
            if 1 <= ii < VRES - 1 and 1 <= jj < VRES - 1 and 1 <= kk < VRES - 1:
                dx = float(ii) - u
                dy = float(jj) - v
                dz = float(kk) - w
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < 4.5:
                    ti.atomic_add(vox[ii, jj, kk], ti.exp(-r2 * 0.65))


def main():
    t0 = time.time()
    n_steps = 920  # Exact peak Harold Edgerton coronet crown eruption (~0.092s physical impact time!)
    for s in range(n_steps):
        substep()
    ti.sync()
    pts = x_p.to_numpy()
    print(f"[MPM] Simulated {n_steps} substeps in {time.time()-t0:.2f}s | y=[{pts[:,1].min():.3f}, {pts[:,1].max():.3f}] p99={np.percentile(pts[:,1], 99):.3f}")

    splat_density()
    ti.sync()
    vol = vox.to_numpy()
    vol = gaussian_filter(vol, sigma=1.05)
    vol[0, :, :] = 0; vol[-1, :, :] = 0
    vol[:, 0, :] = 0; vol[:, -1, :] = 0
    vol[:, :, 0] = 0; vol[:, :, -1] = 0

    from skimage.measure import marching_cubes

    vmax = float(vol.max())
    iso = max(vmax * 0.16, 0.28)  # Captures full shallow pool + flaring 360-deg coronet crown + rim droplets!
    verts, faces, normals, _ = marching_cubes(vol, level=iso)
    # Map voxel space back to clean world meters (centered at x=0, z=0, resting on y=0)
    verts[:, 0] = (verts[:, 0] / (VRES - 1) - 0.5) * 1.68
    verts[:, 1] = (verts[:, 1] / (VRES - 1)) * 1.12
    verts[:, 2] = (verts[:, 2] / (VRES - 1) - 0.5) * 1.68
    verts[:, 1] -= verts[:, 1].min()

    # Taubin-like light Laplacian smoothing (2 iterations) for glossy liquid surface normals
    adj_sum = np.zeros_like(verts)
    adj_cnt = np.zeros(len(verts), dtype=np.float32)
    for _ in range(3):
        adj_sum[:] = 0.0
        adj_cnt[:] = 0.0
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(adj_sum, faces[:, a], verts[faces[:, b]])
            np.add.at(adj_cnt, faces[:, a], 1.0)
            np.add.at(adj_sum, faces[:, b], verts[faces[:, a]])
            np.add.at(adj_cnt, faces[:, b], 1.0)
        avg = adj_sum / np.maximum(adj_cnt[:, None], 1.0)
        verts = 0.62 * verts + 0.38 * avg

    out_obj = MESH_DIR / "crown_splash.obj"
    with out_obj.open("w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for fc in faces:
            f.write(f"f {fc[0]+1} {fc[1]+1} {fc[2]+1}\n")
    print(f"[OK] Exported watertight splash mesh: {out_obj} ({len(verts):,} verts, {len(faces):,} tris) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
