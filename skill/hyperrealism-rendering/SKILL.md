---
name: hyperrealism-rendering
description: >-
  Guides physically based hyperrealism rendering, shader engineering, and scientific A/B visual
  verification across real-time web (WebGL2, Three.js, WebGPU/TSL) and offline GPU engines
  (Blender 4.2 Cycles OptiX, Taichi CUDA, Mitsuba 3). Use when building or debugging photorealistic
  materials, optics (Fresnel, Sellmeier dispersion, thin-film interference, Beer-Lambert absorption,
  Random-Walk SSS, caustics), volumetrics (Rayleigh-Mie atmosphere, multi-bounce clouds, blackbody
  fire and smoke, aurora), micro-surface wear (micro-bevels, patina, wet porosity), camera and
  sensor optics (CoC bokeh, halation, Poisson shot noise), or 2x2 A/B visual comparison plates.
---

# Hyperrealism Rendering

Implements physically grounded rendering, aesthetic art-direction judgment, and multi-regime visual
verification from `380 nm` thin-film optics to `100,000+ km` planetary scales. Every task starts
with appropriateness and visual-restraint judgment (Stage 0), then applies conservation laws, engine
routing, 4-regime A/B ablation, deterministic perceptual critique, and mandatory pixel inspection.

## Dependencies (All Optional, Standalone Compatible)

This skill works standalone with zero companion skills installed. The CLI uses Python 3 standard
library modules for `physics`, `route`, and `capture-web` (and Pillow only for `compose-plate`).

| Skill | Requirement | Purpose |
| :--- | :--- | :--- |
| `uv` | Optional | Runs `scripts/hyperrealism_cli.py` with automatic Pillow injection (`uv run --with pillow`). If `uv` is absent, run `python3 scripts/hyperrealism_cli.py ...` directly. |
| `perf-debug-engineering` | Optional | Handles GPU Roofline profiling, shader occupancy tuning, or memory bandwidth debugging after visual verification passes. |

## Quick Start

1. Probe local engines and select the target stack (use `python3` if `uv` is unavailable):
   ```bash
   uv run "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" route --domain "glacial ice with trapped air bubbles" --scale mm --realtime no --output route.json
   ```
2. Query verified optical constants and derived values:
   ```bash
   uv run "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" physics --topic sellmeier --wavelength-nm 486.1 --output physics.json
   ```
3. Build a 4-regime A/B scene (Baseline, Mechanism 1, Full Physical Model, Stress/Variant View).
4. Render or capture all 4 panels, compose a `2x2` plate, and inspect pixels with `read_file`:
   ```bash
   uv run --with pillow "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" compose-plate --inputs a.png,b.png,c.png,d.png --labels "A. Baseline,B. Mechanism,C. Full Physics,D. Variant" --title "Study Title" --output ab_comparison.png
   ```

## Engine Routing Table

Read `route.json` from `hyperrealism_cli.py route` before writing scene code.

| Physical Phenomenon | Primary Engine | Fallback Engine |
| :--- | :--- | :--- |
| Interactive browser macro/landscape/eye shaders | WebGL2 / Three.js / WebGPU TSL | Standalone HTML WebGL2 |
| Multi-wavelength spectral dispersion & caustics | Mitsuba 3 (`cuda_ad_mono` 25-wl sweep) | Blender Cycles OptiX |
| Geodesics, wave interference, photon caustics, MLS-MPM, orbital aurora, fluid/TAA/atmosphere labs | Taichi CUDA (`arch=ti.cuda`) or PyTorch CUDA (`torch.cuda`) | WebGL2 raymarcher (reduced res) |
| Complex 3D meshes, Random-Walk SSS, 3D hair, 16-64 bounce volumes, cloth, patina | Blender 4.2 Cycles OptiX + OIDN + AgX | Blender CPU Cycles (reduced spp) |

If an offline task requires CUDA, OptiX, or Mitsuba and the local machine lacks them, **stop and ask
the user** to choose between (a) a local WebGL2 or CPU preview fallback, or (b) launching a remote
GPU instance (such as RunPod). If using RunPod, never touch, stop, edit, or terminate any existing
unrelated user Pod, and download every output to local disk immediately after each render.

## Six-Step Art-Directed Verification Workflow

0. **Run the Stage 0 Art-Direction & Appropriateness Gate before coding.** Read
   [references/aesthetic_judgment_and_philosophy.md](./references/aesthetic_judgment_and_philosophy.md)
   and explicitly decide five things before writing shaders or placing lights:
   - *Realism Target (Ferwerda 2003):* Physical (scientific optics), Photoreal (cinematic narrative),
     or Functional (interactive clarity).
   - *0.5-Second Focal Read (Livingstone / Gurney):* One dominant silhouette readable in grayscale
     value contrast before any color is added.
   - *70/20/10 Visual Rest Budget (Itti & Koch / Playdead):* Keep ~70% of the frame quiet (shadow,
     mist, smooth surfaces, lost edges) so the 10% hero focal zone commands attention.
   - *Motivated Key Light & Gamut Mask (Deakins / Gurney):* Anchor lighting to physical in-world
     sources with minimal fill and a cohesive limited hue wedge.
   - *Explicit Suppression List:* Name the tempting effects (chromatic aberration, lens flare, wet
     puddles, heavy bloom, god-rays, uniform micro-noise) deliberately kept **OFF** for this scene.
1. **Ground the physics first.** Look up exact constants (`IOR`, `F0`, `Sellmeier`, `Planck`,
   `Rayleigh/Mie`, `PROSPECT`, `Sabine`) via `hyperrealism_cli.py physics` and
   [references/physics_laws_and_constants.md](./references/physics_laws_and_constants.md). Never
   guess material refractive indices or ad-hoc color curves when measured equations exist.
2. **Check engine pitfalls before coding.** Read the matching section in
   [references/engine_pitfalls_and_fixes.md](./references/engine_pitfalls_and_fixes.md) for your
   chosen engine (Windows Chrome D3D11 FXC, Blender 4.2 node sockets, Taichi LLVM atomics, MLS-MPM
   stress sign, or Mitsuba 3 variants).
3. **Design a 4-regime A/B ablation.** Structure every verification study into four panels:
   - **Panel A (Naive/Sterile Baseline):** Flat shading, wrong IOR, zero bevels, or pinhole clamp.
   - **Panel B (Single Mechanism):** Isolates one physical term (e.g., absorption, bevels, or DoF).
   - **Panel C (Full Physical Model):** Combines geometry, material physics, lighting, and AgX.
   - **Panel D (Stress Angle or Material Variant):** Grazing angle, backlit macro, or contrasting
     physical regime (e.g., autumn senescence, copper flame, Leica brassing, planetary rings).
4. **Capture or render to files.** For HTML/WebGL2 deliverables, run `capture-web`. For offline
   renders, save individual panel PNGs and combine them with `compose-plate`. Keep stdout short.
5. **Run deterministic perceptual critique + mandatory visual self-audit (`v1 -> vN`).** Execute
   `hyperrealism_cli.py critique --image hero.png --intent <mode> --output critique.json` and
   inspect the composed `2x2` plate and hero panel with `read_file`. Check value range (Squint
   Test), 70/30 visual rest, focal salience concentration, Notorious-Six highlight clipping, edge
   clutter, and visual artifacts. If defects appear, fix the underlying geometry, lighting, or
   restraint rules, re-render, and re-inspect before declaring completion.

## Utility Scripts

All subcommands live in [scripts/hyperrealism_cli.py](./scripts/hyperrealism_cli.py). Every command
writes structured data or images to `--output` and exits with code `1` on errors.

### `physics`: Query Constants and Evaluate Equations

```bash
uv run "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" physics --topic all --output physics_all.json
uv run "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" physics --topic fresnel --ior 1.376 --angle-deg 75 --output fresnel.json
uv run "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" physics --topic blackbody --temp-k 2800 --output blackbody.json
```

Topics: `ior`, `sellmeier`, `blackbody`, `fresnel`, `snell`, `atmosphere`, `thinfilm`, `sabine`, `all`.

### `route`: Probe Local Engines and Recommend Stack

```bash
uv run "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" route --domain "wet asphalt neon rain ripples" --scale m --realtime auto --output route.json
```

### `capture-web`: Headless Chrome D3D11 WebGL2 Capture

```bash
uv run "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" capture-web --html "study.html" --queries "hud=0&mode=0,hud=0&mode=1,hud=0&mode=2,hud=0&mode=3" --out-dir "./captures" --output capture_report.json
```

Uses direct `file:///` URLs, `--use-angle=d3d11`, `--ignore-gpu-blocklist`, and `DEVNULL` stdio
redirection to prevent Windows `chrome_crashpad_handler` pipe deadlocks.

### `compose-plate`: Build a 2x2 A/B Comparison Plate

```bash
uv run --with pillow "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" compose-plate --inputs "a.png,b.png,c.png,d.png" --labels "A. Naive,B. Partial,C. Full,D. Variant" --title "Study Comparison" --output "ab_plate.png"
```

### `critique`: Deterministic Perceptual Aesthetics & Appropriateness Audit

```bash
uv run --with pillow "~/.gemini/config/skills/hyperrealism-rendering/scripts/hyperrealism_cli.py" critique --image "hero.png" --intent moody --output "critique.json"
```

Evaluates five literature-backed perceptual metrics (Squint Test value range, 70/30 Areas of Rest,
focal salience concentration, Gamut/AgX Notorious-Six highlight clipping, and interior-vs-border
edge discipline) and returns a `0-100` score plus targeted art-direction diagnostics.

## Reference Library (Load On Demand)

- [references/aesthetic_judgment_and_philosophy.md](./references/aesthetic_judgment_and_philosophy.md):
  Stage 0 Art-Direction Gate, Ferwerda/Durand/Burley/Sobotka/Livingstone/Deakins/Gurney synthesis,
  10-effect appropriateness (`ACTIVATE` vs `SUPPRESS`) matrix, and perceptual critique protocol.

- [references/physics_laws_and_constants.md](./references/physics_laws_and_constants.md): Verified
  equations and tables across optics, fluids, acoustics, biology, atmosphere, and camera sensors.
- [references/engine_pitfalls_and_fixes.md](./references/engine_pitfalls_and_fixes.md): Tested fixes
  for D3D11 FXC, WebGL/Three.js/WebGPU porting (`#21–#30`), Blender 4.2 Cycles OptiX, Taichi 1.7 CUDA,
  PyTorch CUDA, Mitsuba 3, and Windows PowerShell 5.1.
- [references/twenty_study_recipe_catalog.md](./references/twenty_study_recipe_catalog.md):
  Compact lookup of all 53 empirical studies (`#01–#20` core physics + `#21–#30` Hyper3D porting lab
  + `#31–#35` ecosystems, still life, and far-field anti-collapse worlds + `#36–#37` PyTorch CUDA
  2DGS/Mip-Splatting and 7-layer custom GLSL Alpine world + `#38–#40` PhysGaussian MLS-MPM+3DGS,
  differentiable 2DGS training, and interactive WebGL2 FABRIK creature + XPBD cloth + `#41–#43`
  X field-study applied Blender OptiX procedural train station, CUDA Kubelka–Munk/crisp refraction
  optics, and 5-pass WebGL2 crisp FBO + 0.5x Fast GTAO shoreline studio + `#44–#48` WebGL2 3D Boids
  schooling & predator avoidance, sub-1ms 3D VXGI + smoke-transparent shadows, procedural concrete
  fracture + rusty rebar OptiX, 31-wavelength Bragg structural color, and acoustic Faraday cymatics
  + `#49–#50` Aesthetic Intelligence Benchmark + `#51–#53` empirically verified 2014–2026 literature
  frontiers: SSS-Splat WoS-SDF & Visibility Oracle, Flash-Cache CV & ToF ReSTIR gauge, and Material
  Lab multi-bounce Smith, spherical particulate matte, and MaterialClusterGS).
- [references/literature_frontiers_2026.md](./references/literature_frontiers_2026.md):
  Empirically audited 2014–2026 `cs.GR` synthesis (97 arXiv papers + `#51–#53` local benchmarks)
  with Production-Ready Now vs Conditional vs Research-Only deployment tiers and verified boundary
  caveats (thin-slab single-scatter share, Flash Cache thin-occluder variance rise, ToF `O(B)` cost,
  MaterialClusterGS high-frequency texture over-smoothing, and `hpBRDF` Mitsuba 3 scoping).

## Common Mistakes

1. **Declaring completion without pixel inspection.** Code compilation proves zero visual quality.
   Always inspect the rendered PNG with `read_file` and iterate `v1 -> vN` when geometry, exposure,
   or procedural patterns look synthetic.
2. **Using plastic defaults (`IOR = 1.50`, `F0 = 0.04`) on water, ice, or soft tissue.** Water uses
   `n = 1.333` (`F0 = 0.020`), glacial ice uses `n = 1.309` (`F0 = 0.018`), human cornea uses
   `n = 1.376`, and soft biological tissue uses `n = 1.38-1.41`.
3. **Treating Blender 4.2 `ShaderNodeMix` sockets by string name.** `inputs["A"]` and `inputs["B"]`
   collide across float, vector, and color sockets. Index explicitly (`inputs[0]` Factor, `inputs[6]`
   Color A, `inputs[7]` Color B, `outputs[2]` Color Result).
4. **Inverting Cauchy stress sign in Taichi MLS-MPM.** Compressed fluid (`J < 1`) requires positive
   diagonal stress to push grid velocities outward; a negative sign causes instant blow-up.
5. **Clamping HDR to 8-bit `UnsignedByteType` or dropping underwater relative `F0`.** Always keep
   `EffectComposer` in `HalfFloatType` with `BlendFunction.ADD` bloom and `AgX` on the final pass;
   submerged dielectrics use `F0 = ((n_obj - 1.333) / (n_obj + 1.333))^2` (`~0.0035`), never `0.04`.
6. **Using PyTorch `torch.frac(x)` as a drop-in for GLSL `fract(x)`.** `torch.frac(-1.3) = -0.3`
   breaks negative UV quadrants and tile hashes; always compute `x - torch.floor(x)`.
7. **Building multi-object or world-scale scenes with single-object habits.** Always hide internal
   bioluminescent helper point lights from glossy/transmission rays (`visible_glossy = False`), keep
   draped cloth strictly above tabletop `z`, slice cut organic fruit with clean `bmesh` hemispheres,
   and use height-exponential mist (`z = 0..54 m`) rather than uniform fog cubes so the sky zenith
   stays crisp.
8. **Collapsing far-field world detail into smooth primitives (`cones`, `boxes`, `sin(x)` hills).**
   Distant facades (`30–100 m`) need architectural grammar (quoins, cornices, recessed mullions,
   individual roof tiles, overhead trusses) and climbing woody stems; distant mountains (`500 m–2 km`)
   need GPU hydraulic + thermal erosion (`Beyer 2015` + `Musgrave 1989`), aperiodic granite fracturing
   (never periodic `sin(h)` zebra strata), ecologically masked multi-whorl instanced conifers, and
   `4x` far-field crop verification (or `2DGS` + `Mip-Splatting` / `Hierarchical 3DGS` for neural
   splat worlds).
9. **Double-applying sRGB gamma (`pow(x, 1/2.2)`) after AgX contrast curves or pre-blurring transmission FBOs.**
   Standard AgX default-contrast approximations already output display-referred sRGB `[0..1]`; a second
   gamma pass washes dark wet soils and shadows into chalky pastel (`#40`). For glass/liquid refraction,
   sample the transmission FBO crisp (never pre-blur, which erases caustics), apply RGB IOR dispersion,
   and run only high-threshold (`~0.9`) post-frame bloom; keep primary beauty shading at native resolution
   while running Fast GTAO (`0.5x`/`0.25x`) and bloom at reduced resolution.
10. **Tech-Demo Syndrome (activating every optical effect without motivation).** Never layer chromatic
    aberration, artificial lens flares, wet floor puddles, flat fill lights, and uniform micro-noise
    onto a scene just because the engine supports them. Preserve ~70% low-frequency Areas of Rest,
    establish grayscale value hierarchy first, and suppress any effect whose removal does not hurt
    the scene's story, depth, or physical truth.
11. **Applying frontier papers blindly outside their verified validity envelope.** Route thin/back-lit
    SSS to a `κ(τ)` + SDF Walk-on-Spheres + single-scatter hybrid (`arXiv:2606.29387`, because bare
    Dipole gives `T=0` while WoS alone misses `44.35%` front-lit single-scatter at `τ=0.25`); use
    `MaterialClusterGS` (`2606.09018`) on piecewise-uniform 2DGS scenes but raise residual budgets on
    high-frequency woven/wood textures; guard `Flash Cache` control variates (`2409.05867`) against
    uncorrelated thin occluders; keep `VisibilitySplat` (`2610.19847`) for offline 3DGS relighting
    (`0.83 s/img` A6000) and `68-band hpBRDF` (`2509.13779`) inside Mitsuba 3 spectral-polarimetric
    pipelines rather than RGB WebGL2.
