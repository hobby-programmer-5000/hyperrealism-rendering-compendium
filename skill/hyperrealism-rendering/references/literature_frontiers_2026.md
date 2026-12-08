# Literature Frontiers (2014–2026 arXiv Cross-Analysis & Empirical Validation)

Grounded synthesis of 97 full-text `cs.GR` papers (`graphics-papers-4m` corpus, 32 verbatim-verified Tier-1 excerpts) plus primary-text audits and local empirical benchmarks (`Studies #51–#53`, `$0` GPU). Use the deployment tiers below to separate immediately shippable shader/algorithm upgrades from conditional inverse-rendering tools and research-only tracks.

---

## 0. Empirical Deployment Readiness Matrix (`Studies #51–#53`)

| Technique / Paper | Deployment Tier | Verified Empirical Effect (`#51–#53`) | Honest Boundary Caveat |
| :--- | :--- | :--- | :--- |
| **Position-Free Multi-Bounce Smith** ([arXiv:2109.14398](https://arxiv.org/abs/2109.14398)) | **Production-Ready Now** | White Furnace (`α=1.0`): single-bounce `0.4077` (`59.23%` loss) -> full `0.9913`; rough gold (`α=0.7`) preserves `R/B = 4.451` without Kulla-Conty hue shift (`5.057`) | 2 bounces capture most lost energy in real-time 60 FPS WebGL2/WebGPU; biggest win at `α >= 0.5` under direct/NEE lights |
| **Spherical Lambertian Particulate BRDF** ([arXiv:2103.01618](https://arxiv.org/abs/2103.01618)) | **Production-Ready Now** | Exact phase mean cosine `g = -0.444444` (`-4/9`); retro/forward ratio `2.035` (`+45.33%` stronger opposition surge than Oren-Nayar) | Only outperforms height-field models on sparse porous/granular media (dust, terracotta, soot, snow); dense surfaces (`α <= 3`) do not need it |
| **Thin-Geometry `κ(τ)` + Back-Lit WoS-SDF** ([arXiv:2606.29387](https://arxiv.org/abs/2606.29387)) | **Production-Ready (Hybrid)** | Mean reflectance err `22.82% -> 4.97%`; back-lit transmission err `100.0% -> 4.37%`; scaling exponents `α_R = 2.142`, `α_T = 1.042` | At `τ = 0.25`, single-scattering is `44.35%` of front-lit reflectance (paper: WoS wins only `1/4` raw-error cases overall). Always pair with near-field single-scatter |
| **Flash Cache Control Variate** ([arXiv:2409.05867](https://arxiv.org/abs/2409.05867)) | **Conditional (Inverse)** | Cuts gradient bias `0.0968 -> 0.0100`, variance `-16.57x` vs 4-spp MC, inverse albedo MAE `0.1017 -> 0.0254` (`-75.1%`) | Section 6 stress test: if fast cache misses a thin near-field occluder, estimator stays unbiased but variance rises `+11.48%` over vanilla MC |
| **ToF ReSTIR Average-Gradient Gauge** ([arXiv:2605.11536](https://arxiv.org/abs/2605.11536)) | **Conditional (ToF/NLOS)** | Gate validity `20.55% -> 94.05%` bijective; median reversibility `2.01e-15` (vs naive grad `15.58%` pass); transient MSE `-12.06x` | Transient/time-gated only (not general steady-state); no mixed specular-ToF manifold; `B`-bin histogram efficiency falls to `2.95%` at `B = 128` |
| **MaterialClusterGS Global Palette** ([arXiv:2606.09018](https://arxiv.org/abs/2606.09018)) | **Conditional (2DGS IR)** | 4-material piecewise-uniform scene: albedo MAE `0.0911 -> 0.0525` (`-42.36%`), removes shadow baking | Section 7 stress test: high-frequency 2D multi-hue weave/wood texture degrades MAE by `+308.05%` under `K = 8` palette quantization |
| **VisibilitySplat Sparse Oracle** ([arXiv:2610.19847](https://arxiv.org/abs/2610.19847)) | **Conditional (Offline 3DGS)** | Commutative transmittance order error `1.25e-16`; albedo MAE `-97.77%`; relighting PSNR `+18.19 dB` | Offline cost: `0.83 s/img` (`436 ms` visibility pass) on RTX A6000; single masked static objects, direct lighting only, fixed dielectric `F0 = 0.04` |
| **68-Band `hpBRDF` (`414–950 nm`)** ([arXiv:2509.13779](https://arxiv.org/abs/2509.13779)) | **Research-Only (Mitsuba 3)** | `13 GB/material` Mueller table compresses `93,366x` to `146 kB` (`4x256` MLP); `94.50%` physical validity | Only 14 spheres (`13–35 h` capture each); requires spectral-polarimetric renderer (`Mitsuba 3`), not a drop-in for RGB WebGL2/3DGS |

---

## 1. Subsurface Scattering (SSS) Regime Routing

| Regime / Geometry | Correct Method | Pitfall to Avoid | Primary Evidence |
| :--- | :--- | :--- | :--- |
| Thin, back-lit, or curved geometry (`τ < 1.5`) | **Regime-aware hybrid:** `κ(τ)` front-lit slab factor + **SDF Walk-on-Spheres** back-lit (`n·l < 0`) + near-field single-scatter | Bare **Dipole diffusion** inflates thin front-lit albedo (`+C e^{-2τ}`, up to `87.5%` err at `τ = 0.25`) and predicts `T = 0`; WoS alone misses `44.35%` single-scatter at `τ = 0.25` | [arXiv:2606.29387](https://arxiv.org/abs/2606.29387) |
| Transparent / low-optical-depth regions | **Radiative transport / Random-Walk** | Classical diffusion produces non-physical radiative fluxes | [arXiv:1403.8105](https://arxiv.org/abs/1403.8105) |
| Skin / biophysical spectral SSS | **Biophysical spectral parameterization + Random-Walk** | Manual artist-authored RGB profiles miss dermal optical absorption | [arXiv:2606.27604](https://arxiv.org/abs/2606.27604) |
| 3DGS scenes with translucent objects | **Explicit 3DGS surface + implicit volumetric scattering** | Vanilla 3DGS approximates surfaces only and excludes refractive caustics | [arXiv:2408.12282](https://arxiv.org/abs/2408.12282), [arXiv:2604.13333](https://arxiv.org/abs/2604.13333) |

**Actionable Rule:** Never use bare Dipole diffusion on thin or back-lit silhouettes, and never assume diffusion/WoS alone solves front-lit thin geometry; combine `κ(τ)` reflectance scaling, WoS back-lit transmission (using continuous linear zero-crossing SDF thickness to avoid contour rings), and an explicit Henyey-Greenstein single-scattering term.

---

## 2. 3DGS / 2DGS Relighting & Inverse Rendering Rules

1. **Do not trust undefined Gaussian normals without geometry regularization.**
   - Vanilla 3DGS primitives have undefined surface normals ([arXiv:2408.13370](https://arxiv.org/abs/2408.13370)) and discrete splats resist geometry constraints ([arXiv:2507.15629](https://arxiv.org/abs/2507.15629)). Couple continuous SDF/surfel priors or use normal-free bidirectional scattering (`BiGS`) ([arXiv:2311.16043](https://arxiv.org/abs/2311.16043)).
2. **Match palette constraints to texture frequency.**
   - Unconstrained per-Gaussian BRDFs absorb shadows and normal jitter into noisy albedo ([arXiv:2606.09018](https://arxiv.org/abs/2606.09018)). On piecewise-uniform objects, a compact global `K`-palette (`K=8 +Merge`, `eps=0.08`, top-16% refinement) cuts albedo MAE by `42.36%`. On high-frequency wood grain or woven textiles, raise per-splat residual capacity or separate texture maps so the palette does not over-smooth detail (`+308%` error if quantized aggressively).
3. **Separate offline BVH visibility oracles from real-time proxy visibility.**
   - Rasterized splatting G-buffers disagree with secondary path-traced rays ([arXiv:2606.09606](https://arxiv.org/abs/2606.09606), [arXiv:2607.22780](https://arxiv.org/abs/2607.22780)). In offline 3DGS inverse rendering, commutative transmittance `T = prod(1 - delta_i)` (`VisibilitySplat`, [arXiv:2610.19847](https://arxiv.org/abs/2610.19847)) eliminates depth sorting and boosts relighting PSNR (`+18.19 dB`), but costs `0.83 s/frame` on an RTX A6000; in real-time WebGL2/WebGPU, substitute low-step SDF/sphere-proxy transmittance marching.
4. **Use explicit area emitters for indoor / near-field relighting.**
   - Far-field environment maps violate inverse-square attenuation and cast unrealistic near-field shadows ([arXiv:2606.28635](https://arxiv.org/abs/2606.28635), [arXiv:2605.09024](https://arxiv.org/abs/2605.09024)).
5. **Do not expect surface-only 3DGS relighting to handle refraction or caustics.**
   - Screen-space 3DGS shading excludes refractive/transmissive caustics ([arXiv:2408.12282](https://arxiv.org/abs/2408.12282), [arXiv:2606.09606](https://arxiv.org/abs/2606.09606)); route caustics to path guiding or hybrid ray/photon transport ([arXiv:2403.03641](https://arxiv.org/abs/2403.03641)).

---

## 3. Bias, Variance & Microfacet Transport Rules

- **Radiance Cache Gradient Bias -> Control Variate (with Correlation Guard):** Direct radiance caches ([arXiv:2106.12372](https://arxiv.org/abs/2106.12372)) bias inverse-rendering gradients (`MAE 0.1017`). Using the fast cache as an unbiased control variate (`Flash Cache`, [arXiv:2409.05867](https://arxiv.org/abs/2409.05867)) eliminates bias and cuts variance `16.57x` when correlated, but increases variance (`+11.48%`) if the fast cache misses thin near-field occluders; fall back to pure MC/MIS in low-correlation regions.
- **ReSTIR Path-Length Gauge (ToF / Transient Only):** Naive steady-state ReSTIR reuse violates narrow optical path-length gates (`79.45%` violation). Use the symmetric average-gradient gauge + 2D Newton iteration + bijectivity check (`94.05%` valid, `2.01e-15` median reversibility, `-12.06x` MSE, [arXiv:2605.11536](https://arxiv.org/abs/2605.11536)). Keep histogram bin counts `B` bounded (`O(B)` cost degradation) and do not conflate with steady-state inverse rendering.
- **High-Roughness Microfacet & Particulate Matte BRDFs:** Single-bounce Smith GGX loses `59.23%` energy at `α = 1.0`; apply position-free multiple-bounce compensation ([arXiv:2109.14398](https://arxiv.org/abs/2109.14398)) to preserve per-bounce `F^k` metallic saturation. On porous/dusty matte media, use d'Eon's spherical Lambertian scatterer BRDF (`g = -4/9`, `+45.33%` opposition surge vs Oren-Nayar, [arXiv:2103.01618](https://arxiv.org/abs/2103.01618)).
- **Volumetric Denoiser & GPU Wavefront Bottlenecks:** Real-time G-buffer denoisers degrade on VPT ([arXiv:2106.08034](https://arxiv.org/abs/2106.08034)), and GPU path-tracer speed is often limited by memory latency and synchronization rather than raw ALU ([arXiv:2605.27323](https://arxiv.org/abs/2605.27323)).

---

## 4. Verified Frontier Studies (`#51–#53`)

| Study ID | Title | Verified Implementation & Result | Engine Stack | Key Citations |
| :--- | :--- | :--- | :--- | :--- |
| `#51` | **SSS-Splat** | MC slab scaling proof (`α_R=2.142`, `α_T=1.042`, Dipole err `22.8%->4.97%`, back-lit `100%->4.37%`) + commutative visibility oracle (`+18.19 dB`) + 60 FPS WebGL2 Demo #8 (`100/100` critique) | Python/NumPy + WebGL2 | [arXiv:2606.29387](https://arxiv.org/abs/2606.29387), [arXiv:1403.8105](https://arxiv.org/abs/1403.8105), [arXiv:2610.19847](https://arxiv.org/abs/2610.19847) |
| `#52` | **Flash-Cache CV & ToF ReSTIR** | Differentiable inverse-rendering CV proof (`-16.57x` var, `-75.1%` MAE, Sec.6 `+11.48%` thin-occluder caveat) + ToF average-gradient gauge (`94.05%` bijective, `2.01e-15` med rev, `-12.06x` MSE, Sec.4.5 `O(B)` scaling) (`100/100` critique) | Python/NumPy + Pillow | [arXiv:2409.05867](https://arxiv.org/abs/2409.05867), [arXiv:2106.12372](https://arxiv.org/abs/2106.12372), [arXiv:2605.11536](https://arxiv.org/abs/2605.11536) |
| `#53` | **Material Lab** | White Furnace (`0.4077 -> 0.9913`), gold `F^k` saturation (`4.451`), Spherical Lambert (`g=-0.444444`, `+45.33%` surge), MaterialClusterGS (`-42.36%` MAE vs Sec.7 `+308%` weave caveat), `hpBRDF` audit + 60 FPS WebGL2 Demo #9 (`100/100` critique) | Python/NumPy + WebGL2 | [arXiv:2109.14398](https://arxiv.org/abs/2109.14398), [arXiv:2103.01618](https://arxiv.org/abs/2103.01618), [arXiv:2606.09018](https://arxiv.org/abs/2606.09018), [arXiv:2509.13779](https://arxiv.org/abs/2509.13779) |
