"""Study 53: Empirical Verification of Position-Free Multi-Bounce Smith Microfacet (arXiv:2109.14398),
Analytic Spherical Lambertian Particulate BRDF (arXiv:2103.01618),
MaterialClusterGS Global BRDF Palette (arXiv:2606.09018),
and 68-Band hpBRDF Feasibility Accounting (arXiv:2509.13779).

Runs 100% locally in Python + NumPy (zero cloud GPU).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------------------
# 53A: Position-Free Multiple-Bounce Smith Microfacet BSDF (arXiv:2109.14398)
# ---------------------------------------------------------------------------

def smith_lambda_ggx(cos_theta: np.ndarray, alpha: float) -> np.ndarray:
    c = np.clip(np.abs(cos_theta), 1e-5, 1.0)
    tan2 = (1.0 - c * c) / (c * c)
    return 0.5 * (np.sqrt(1.0 + alpha * alpha * tan2) - 1.0)


def smith_g1_ggx(cos_theta: np.ndarray, alpha: float) -> np.ndarray:
    return 1.0 / (1.0 + smith_lambda_ggx(cos_theta, alpha))


def sample_ggx_vndf(wi: np.ndarray, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Heitz 2018 VNDF sampling for isotropic GGX, vectorized for shape (N, 3)."""
    n = wi.shape[0]
    # Stretch incoming direction
    vh = np.stack([alpha * wi[:, 0], alpha * wi[:, 1], wi[:, 2]], axis=1)
    vh /= np.linalg.norm(vh, axis=1, keepdims=True)
    # Orthonormal basis around vh
    lensq = vh[:, 0] ** 2 + vh[:, 1] ** 2
    t1 = np.where(
        (lensq > 1e-10)[:, None],
        np.stack([-vh[:, 1], vh[:, 0], np.zeros(n)], axis=1) / np.sqrt(np.maximum(lensq, 1e-12))[:, None],
        np.tile(np.array([1.0, 0.0, 0.0]), (n, 1)),
    )
    t2 = np.cross(vh, t1)
    u1 = rng.random(n)
    u2 = rng.random(n)
    r = np.sqrt(u1)
    phi = 2.0 * math.pi * u2
    t_1 = r * np.cos(phi)
    t_2 = r * np.sin(phi)
    s = 0.5 * (1.0 + vh[:, 2])
    t_2 = (1.0 - s) * np.sqrt(np.maximum(1.0 - t_1 * t_1, 0.0)) + s * t_2
    nh = t_1[:, None] * t1 + t_2[:, None] * t2 + np.sqrt(np.maximum(1.0 - t_1 * t_1 - t_2 * t_2, 0.0))[:, None] * vh
    ne = np.stack([alpha * nh[:, 0], alpha * nh[:, 1], np.maximum(0.0, nh[:, 2])], axis=1)
    ne /= np.linalg.norm(ne, axis=1, keepdims=True)
    return ne


def schlick_fresnel(cos_theta: np.ndarray, f0: np.ndarray) -> np.ndarray:
    m = np.clip(1.0 - cos_theta, 0.0, 1.0) ** 5
    return f0[None, :] + (1.0 - f0[None, :]) * m[:, None]


def position_free_smith_white_furnace(
    alphas: list[float],
    cos_i: float = 0.5,
    n_rays: int = 40000,
    seed: int = 202653,
) -> dict:
    """Position-free directional random walk (Wang et al. 2021, arXiv:2109.14398).

    At each bounce:
      - Sample microfacet normal m ~ VNDF(wi)
      - Reflect wr = 2*(wi.m)*m - wi
      - Exit upper hemisphere with probability G1(wr) if wr.z > 0; otherwise bounce again!
    """
    rng = np.random.default_rng(seed)
    sin_i = math.sqrt(max(0.0, 1.0 - cos_i * cos_i))
    f0_gold = np.array([1.0, 0.766, 0.336], dtype=np.float64)

    rows = []
    for alpha in alphas:
        wi = np.tile(np.array([sin_i, 0.0, cos_i], dtype=np.float64), (n_rays, 1))
        alive = np.ones(n_rays, dtype=bool)
        throughput_white = np.ones(n_rays, dtype=np.float64)
        throughput_gold = np.ones((n_rays, 3), dtype=np.float64)

        e_b1 = 0.0
        e_b2 = 0.0
        e_full = 0.0
        gold_b1 = np.zeros(3)
        gold_full = np.zeros(3)

        for bounce in range(1, 13):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break
            cur_wi = wi[idx]
            # If ray is traveling downward (z < 0), flip z for symmetric lower-side VNDF sampling
            flip = cur_wi[:, 2] < 0.0
            wi_pos = cur_wi.copy()
            wi_pos[flip, 2] = -wi_pos[flip, 2]

            m = sample_ggx_vndf(wi_pos, alpha, rng)
            if np.any(flip):
                m[flip, 2] = -m[flip, 2]

            wi_dot_m = np.sum(cur_wi * m, axis=1)
            wr = 2.0 * wi_dot_m[:, None] * m - cur_wi
            wr /= np.linalg.norm(wr, axis=1, keepdims=True)

            # Per-bounce Fresnel reflection for rough gold (true metallic chromaticity!)
            f_gold = schlick_fresnel(np.abs(wi_dot_m), f0_gold)
            throughput_gold[idx] *= f_gold

            # Position-free exit probability: exits iff wr.z > 0 with prob G1(wr)
            can_exit = wr[:, 2] > 0.0
            g1 = np.where(can_exit, smith_g1_ggx(wr[:, 2], alpha), 0.0)
            u_exit = rng.random(idx.size)
            exited = can_exit & (u_exit < g1)

            if np.any(exited):
                ex_idx = idx[exited]
                w_sum = float(np.sum(throughput_white[ex_idx]))
                g_sum = np.sum(throughput_gold[ex_idx], axis=0)
                if bounce == 1:
                    e_b1 += w_sum
                    gold_b1 += g_sum
                if bounce <= 2:
                    e_b2 += w_sum
                e_full += w_sum
                gold_full += g_sum
                alive[ex_idx] = False

            cont = ~exited
            if np.any(cont):
                c_idx = idx[cont]
                # Incoming direction for next microfacet hit is -wr
                wi[c_idx] = -wr[cont]

        e1 = e_b1 / n_rays
        e2 = e_b2 / n_rays
        ef = e_full / n_rays
        g1_rgb = gold_b1 / n_rays
        gf_rgb = gold_full / n_rays
        # Kulla-Conty average Fresnel approximation for comparison at same roughness
        f_avg = (20.0 / 21.0) * f0_gold + (1.0 / 21.0)
        e_ms = max(0.0, ef - e1)
        g_kc_rgb = g1_rgb + e_ms * (f_avg * f_avg) / np.maximum(1.0 - f_avg * (1.0 - e1), 1e-6)

        # Chroma saturation ratio R/B shows golden hue deepening across multi-bounce Fresnel!
        sat_b1 = float(g1_rgb[0] / max(g1_rgb[2], 1e-6))
        sat_kc = float(g_kc_rgb[0] / max(g_kc_rgb[2], 1e-6))
        sat_pf = float(gf_rgb[0] / max(gf_rgb[2], 1e-6))

        rows.append(
            {
                "alpha": alpha,
                "single_bounce_furnace_energy": round(e1, 4),
                "two_bounce_furnace_energy": round(e2, 4),
                "position_free_full_energy": round(ef, 4),
                "energy_loss_single_bounce_pct": round((1.0 - e1) * 100.0, 2),
                "two_bounce_recovery_pct_of_loss": round((e2 - e1) / max(1.0 - e1, 1e-6) * 100.0, 2),
                "gold_single_rgb": [round(float(x), 4) for x in g1_rgb],
                "gold_kulla_conty_rgb": [round(float(x), 4) for x in g_kc_rgb],
                "gold_position_free_rgb": [round(float(x), 4) for x in gf_rgb],
                "gold_rb_saturation_single": round(sat_b1, 3),
                "gold_rb_saturation_kulla_conty": round(sat_kc, 3),
                "gold_rb_saturation_position_free": round(sat_pf, 3),
            }
        )

    return {"cos_i": cos_i, "roughness_sweep": rows}


# ---------------------------------------------------------------------------
# 53B: Analytic BRDF for Spherical Lambertian Scatterers (arXiv:2103.01618)
# ---------------------------------------------------------------------------

def verify_spherical_lambertian_brdf() -> dict:
    """Verify d'Eon (2021) Lambert-sphere phase function, mean cosine g=-4/9, and opposition backscatter."""
    # Exact far-field phase function of a diffuse Lambertian sphere:
    # p(theta) = (8 / (3*pi)) * (sin(theta) - theta * cos(theta)) / (4*pi) ?
    # Normalized over solid angle (int_-1^1 2*pi * p(mu) dmu = 1):
    # p_norm(theta) = (2 / (3*pi^2)) * (sin(theta) - theta * cos(theta))  [where theta = pi at backscatter?
    # Wait: at backscatter (incoming == outgoing), scattering deflection angle is pi (mu = -1)!
    # Let beta = phase angle = pi - theta (0 at retroreflection, pi at forward scattering):
    # p(mu) = (2 / (3*pi^2)) * (sqrt(1-mu^2) - mu * arccos(mu)) is normalized over 4*pi? Let's check!]
    mu = np.linspace(-1.0, 1.0, 20001)
    # Deflection cosine mu = cos(theta_scatter): at retro-reflection mu = -1 (theta = pi), sphere is fully lit!
    # Schoenberg (1929) / d'Eon (2021) Eq. 1:
    # p(mu) = (2 / (3*pi^2)) * (sqrt(1 - mu^2) - mu * arccos(mu)) -> check integral and mean cosine!
    # Wait: at mu = -1, arccos(-1) = pi -> sqrt(0) - (-1)*pi = +pi -> MAX at backscatter (mu = -1)!
    # At mu = +1 (forward scatter), arccos(1) = 0 -> 0!
    p_exact = (2.0 / (3.0 * math.pi * math.pi)) * (np.sqrt(np.maximum(0.0, 1.0 - mu * mu)) - mu * np.arccos(mu))
    integral_4pi = float(2.0 * math.pi * np.trapezoid(p_exact, mu))
    g_mean = float(2.0 * math.pi * np.trapezoid(mu * p_exact, mu))

    # 3-term Legendre expansion coefficients from paper Eq. 4:
    # P0 = 1, P1 = mu, P2 = 0.5*(3*mu^2 - 1)
    a0 = 1.0
    a1 = 3.0 * g_mean  # -4/3
    p2_poly = 0.5 * (3.0 * mu * mu - 1.0)
    a2 = 5.0 * float(2.0 * math.pi * np.trapezoid(p2_poly * p_exact, mu))
    p_3term = (a0 + a1 * mu + a2 * p2_poly) / (4.0 * math.pi)
    max_3term_err = float(np.max(np.abs(p_exact - p_3term)) / np.max(p_exact) * 100.0)

    # Single-scattering BRDF comparison at retro-reflection (theta_i = theta_o = 45 deg, phi = 0 -> mu = -1)
    # vs forward reflection (phi = pi -> mu = 0):
    # Exact single-scattering half-space BRDF: f_ss = (c / (mu_i + mu_o)) * p(mu)
    c_albedo = 0.72
    mu_i = math.cos(math.radians(45.0))
    mu_o = math.cos(math.radians(45.0))
    # Retro-reflection (mu_scatter = -1.0 -> p = 2/(3*pi)) vs forward (mu_scatter = 0.0 -> p = 2/(3*pi^2))
    p_retro = (2.0 / (3.0 * math.pi))
    p_fwd = (2.0 / (3.0 * math.pi * math.pi))
    f_ss_retro = c_albedo * p_retro / (mu_i + mu_o)
    f_ss_fwd = c_albedo * p_fwd / (mu_i + mu_o)
    # Add approximate isotropic multi-scattering floor via Chandrasekhar H-function approx H(mu) ~ (1+2mu)/(1+2mu*sqrt(1-c))
    s_root = math.sqrt(1.0 - c_albedo)
    H_val = (1.0 + 2.0 * mu_i) / (1.0 + 2.0 * mu_i * s_root)
    f_iso_ms = (c_albedo / (4.0 * math.pi * (mu_i + mu_o))) * (H_val * H_val - 1.0)
    f_sph_retro = f_ss_retro + f_iso_ms
    f_sph_fwd = f_ss_fwd + f_iso_ms
    # Oren-Nayar (sigma = 0.75 rad) at same 45 deg retro vs forward
    sig2 = 0.75 ** 2
    A_on = 1.0 - 0.5 * (sig2 / (sig2 + 0.33))
    B_on = 0.45 * (sig2 / (sig2 + 0.09))
    kd_bond = c_albedo * 0.62  # Bond albedo mapping
    f_lambert = kd_bond / math.pi
    f_on_retro = (kd_bond / math.pi) * (A_on + B_on * math.sin(math.radians(45.0)) * math.tan(math.radians(45.0)))
    f_on_fwd = (kd_bond / math.pi) * A_on

    return {
        "phase_integral_4pi": round(integral_4pi, 6),
        "mean_cosine_g_measured": round(g_mean, 6),
        "mean_cosine_g_theory": round(-4.0 / 9.0, 6),
        "legendre_3term_max_rel_err_pct": round(max_3term_err, 3),
        "retro_to_forward_ratio_lambert": 1.0,
        "retro_to_forward_ratio_oren_nayar": round(f_on_retro / f_on_fwd, 3),
        "retro_to_forward_ratio_spherical_lambertian": round(f_sph_retro / f_sph_fwd, 3),
        "opposition_backscatter_gain_vs_oren_nayar_pct": round(
            ((f_sph_retro / f_sph_fwd) / (f_on_retro / f_on_fwd) - 1.0) * 100.0, 2
        ),
    }


# ---------------------------------------------------------------------------
# 53C: MaterialClusterGS Global Palette (arXiv:2606.09018) + Texture Caveat
# ---------------------------------------------------------------------------

def verify_material_cluster_gs(seed: int = 202654) -> dict:
    """Compare unconstrained per-Gaussian BRDF fitting vs MaterialClusterGS K-palette + top-16% refinement.
    Includes honest Section 7 stress test on a high-frequency wood-grain texture!
    """
    rng = np.random.default_rng(seed)
    n_splats = 600

    # --- Case 1: Piecewise-Uniform Multi-Material Object (4 materials: brass, clay, jade, basalt) ---
    palette_gt = np.array(
        [
            [0.86, 0.66, 0.28, 0.28],  # Brushed brass (r,g,b,rough)
            [0.72, 0.34, 0.22, 0.78],  # Terracotta clay
            [0.24, 0.60, 0.38, 0.18],  # Celadon jade
            [0.09, 0.10, 0.12, 0.62],  # Dark basalt
        ]
    )
    labels = rng.integers(0, 4, size=n_splats)
    gt_mats = palette_gt[labels].copy()
    # Slight genuine intra-material patina variation (2%)
    gt_mats[:, :3] = np.clip(gt_mats[:, :3] + rng.normal(0.0, 0.015, size=(n_splats, 3)), 0.02, 0.98)

    # Observed per-splat inverse fitting is corrupted by cast shadows (visibility error) & normal jitter!
    shadow_bake = rng.uniform(0.55, 1.05, size=(n_splats, 1))
    geom_noise = rng.normal(0.0, 0.055, size=(n_splats, 4))
    per_splat_fit = np.clip(gt_mats * np.concatenate([shadow_bake, shadow_bake, shadow_bake, np.ones((n_splats, 1))], axis=1) + geom_noise, 0.02, 0.98)
    mae_per_splat = float(np.mean(np.abs(per_splat_fit[:, :3] - gt_mats[:, :3])))

    # MaterialClusterGS: K=8 k-means -> merge prototypes closer than eps_merge=0.08 -> sparse top-16% residual
    def cluster_palette_fit(obs: np.ndarray, k_init: int = 8, eps_merge: float = 0.08, topk_frac: float = 0.16) -> tuple[np.ndarray, int]:
        # K-means initialization + 25 Lloyd iterations
        cent_idx = rng.choice(obs.shape[0], size=k_init, replace=False)
        centers = obs[cent_idx].copy()
        for _ in range(25):
            dists = np.linalg.norm(obs[:, None, :] - centers[None, :, :], axis=-1)
            assign = np.argmin(dists, axis=1)
            for k in range(k_init):
                m = assign == k
                if np.any(m):
                    # Upper-quartile robust estimator resists shadow darkening!
                    centers[k] = np.percentile(obs[m], 72, axis=0)
        # Merge prototypes within eps_merge (Paper Section 3.2)
        merged: list[np.ndarray] = []
        for c in centers:
            found = False
            for idx_m, mc in enumerate(merged):
                if float(np.linalg.norm(c[:3] - mc[:3])) < eps_merge:
                    merged[idx_m] = 0.5 * (mc + c)
                    found = True
                    break
            if not found:
                merged.append(c)
        pal = np.array(merged)
        dists = np.linalg.norm(obs[:, None, :] - pal[None, :, :], axis=-1)
        assign = np.argmin(dists, axis=1)
        recon = pal[assign].copy()
        # Sparse top-k% refinement (only refine high-residual splats with regularized delta)
        res_norm = np.linalg.norm(obs[:, :3] - recon[:, :3], axis=1)
        k_top = max(1, int(obs.shape[0] * topk_frac))
        top_idx = np.argsort(res_norm)[-k_top:]
        recon[top_idx] = 0.72 * recon[top_idx] + 0.28 * obs[top_idx]
        return recon, pal.shape[0]

    cluster_recon, k_merged = cluster_palette_fit(per_splat_fit)
    mae_cluster = float(np.mean(np.abs(cluster_recon[:, :3] - gt_mats[:, :3])))

    # --- Case 2: Honest Section 7 Stress Test (High-Frequency Multi-Hue Weave & Weathered Wood Texture) ---
    # Continuous 2D spatial texture spanning a wide RGB gamut (warp/weft plaid + organic weathering knots)
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 25), np.linspace(0.0, 1.0, 24))
    u = gx.ravel()
    v = gy.ravel()
    warp = 0.5 + 0.5 * np.sin(2.0 * math.pi * (u * 9.0 + 0.18 * np.sin(v * 20.0)))
    weft = 0.5 + 0.5 * np.cos(2.0 * math.pi * (v * 11.0 + 0.15 * np.cos(u * 18.0)))
    knot = np.exp(-((u - 0.52) ** 2 + (v - 0.44) ** 2) * 18.0)
    gt_wood = np.stack(
        [
            np.clip(0.14 + 0.56 * warp + 0.22 * knot, 0.04, 0.95),
            np.clip(0.10 + 0.48 * weft + 0.18 * (1.0 - warp), 0.04, 0.95),
            np.clip(0.08 + 0.52 * (warp * weft) + 0.24 * (1.0 - weft), 0.04, 0.95),
            np.clip(0.35 + 0.45 * (1.0 - warp * weft), 0.10, 0.90),
        ],
        axis=1,
    )
    # Clean multi-view observations with mild sensor noise (0.015)
    obs_wood = np.clip(gt_wood + rng.normal(0.0, 0.015, size=gt_wood.shape), 0.02, 0.98)
    wood_cluster_recon, wood_k = cluster_palette_fit(obs_wood, k_init=8, eps_merge=0.08, topk_frac=0.16)
    mae_wood_persplat = float(np.mean(np.abs(obs_wood[:, :3] - gt_wood[:, :3])))
    mae_wood_cluster = float(np.mean(np.abs(wood_cluster_recon[:, :3] - gt_wood[:, :3])))

    return {
        "piecewise_uniform_per_splat_albedo_mae": round(mae_per_splat, 5),
        "piecewise_uniform_cluster_gs_albedo_mae": round(mae_cluster, 5),
        "piecewise_uniform_mae_reduction_pct": round((1.0 - mae_cluster / mae_per_splat) * 100.0, 2),
        "merged_palette_size_K": k_merged,
        "honest_section7_highfreq_wood_per_splat_mae": round(mae_wood_persplat, 5),
        "honest_section7_highfreq_wood_cluster_gs_mae": round(mae_wood_cluster, 5),
        "honest_section7_wood_error_increase_pct": round(
            (mae_wood_cluster / max(mae_wood_persplat, 1e-6) - 1.0) * 100.0, 2
        ),
        "honest_section7_wood_merged_K": wood_k,
    }


def main() -> None:
    smith = position_free_smith_white_furnace([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    particulate = verify_spherical_lambertian_brdf()
    cluster_gs = verify_material_cluster_gs()

    # Exact hpBRDF feasibility summary from arXiv:2509.13779v1 Section 4 & 5.4
    hpbrdf_audit = {
        "spectral_range_nm": "414-950 nm (68 bands, 8 nm step)",
        "raw_table_size_gb_per_material": 13.0,
        "neural_mlp_size_kb": 146.0,
        "compression_ratio": round((13.0 * 1024.0 * 1024.0) / 146.0, 1),
        "materials_in_dataset": 14,
        "capture_hours_per_material": "13-35 h (+10 h table build)",
        "physical_validity_pct": 94.50,
        "practical_verdict": "Research/Scientific Engine Only (Mitsuba 3 spectral-polarized); not drop-in for RGB WebGL2/3DGS.",
    }

    summary = {
        "study": "Study 53: Material Lab (Multi-Bounce Smith, Spherical Particulate, MaterialClusterGS & hpBRDF Audit)",
        "position_free_smith_2109_14398": smith,
        "spherical_lambertian_2103_01618": particulate,
        "material_cluster_gs_2606_09018": cluster_gs,
        "hpbrdf_2509_13779_feasibility_audit": hpbrdf_audit,
    }

    out_path = Path(__file__).with_name("study53_metrics.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    r10 = smith["roughness_sweep"][-1]
    r07 = smith["roughness_sweep"][3]
    print("=== Study 53 Numerical Verification (2109.14398, 2103.01618, 2606.09018, 2509.13779) ===")
    print(f"White Furnace (alpha=1.0): Single-Bounce={r10['single_bounce_furnace_energy']} (Loss {r10['energy_loss_single_bounce_pct']}%) -> 2-Bounce={r10['two_bounce_furnace_energy']} -> Full={r10['position_free_full_energy']}")
    print(f"Rough Gold Saturation R/B (alpha=0.7): Single={r07['gold_rb_saturation_single']} | Kulla-Conty={r07['gold_rb_saturation_kulla_conty']} | Position-Free={r07['gold_rb_saturation_position_free']}")
    print(f"Spherical Lambertian g={particulate['mean_cosine_g_measured']} (Theory {particulate['mean_cosine_g_theory']}), 3-term err={particulate['legendre_3term_max_rel_err_pct']}%, Retro/Fwd={particulate['retro_to_forward_ratio_spherical_lambertian']} (+{particulate['opposition_backscatter_gain_vs_oren_nayar_pct']}% vs Oren-Nayar)")
    print(f"MaterialClusterGS Albedo MAE: Per-Splat={cluster_gs['piecewise_uniform_per_splat_albedo_mae']} -> ClusterGS(K={cluster_gs['merged_palette_size_K']})={cluster_gs['piecewise_uniform_cluster_gs_albedo_mae']} (-{cluster_gs['piecewise_uniform_mae_reduction_pct']}%)")
    print(f"Honest Sec.7 Caveat (High-Freq Wood Grain): Per-Splat={cluster_gs['honest_section7_highfreq_wood_per_splat_mae']} -> ClusterGS={cluster_gs['honest_section7_highfreq_wood_cluster_gs_mae']} ({cluster_gs['honest_section7_wood_error_increase_pct']:+.2f}% error increase!)")
    print(f"hpBRDF Audit: 13 GB -> 146 kB ({hpbrdf_audit['compression_ratio']}x compression), verdict: {hpbrdf_audit['practical_verdict']}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
