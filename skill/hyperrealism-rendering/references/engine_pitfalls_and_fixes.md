# Engine Pitfalls and Verified Fixes

Empirical bugs encountered and resolved across 33 hyperrealism studies (`#01` to `#33`, covering
core single-scale physics `#01–#20`, Hyper3D porting labs `#21–#30`, and multi-object/ecosystem/world
scenes `#31–#33`). Check the matching engine section before writing code.

## 1. Windows Headless Chrome WebGL2 and D3D11 FXC

### Crashpad Pipe Deadlock
- **Symptom:** `subprocess.run(..., capture_output=True)` hangs until timeout when invoking
  `chrome.exe --headless=new` on Windows.
- **Cause:** `chrome_crashpad_handler` inherits stdout/stderr pipes and keeps them open after the
  main process exits.
- **Fix:** Always redirect `stdout=subprocess.DEVNULL` and `stderr=subprocess.DEVNULL`, and pass
  `--disable-crash-reporter`.

### Python `SimpleHTTPRequestHandler` Hang
- **Symptom:** Sequential captures hang waiting on persistent HTTP keep-alive sockets.
- **Fix:** Load self-contained HTML files directly with `file:///` URIs and append `?hud=0` so the
  page renders one deterministic frame without an endless `requestAnimationFrame` loop.

### D3D11 ANGLE FXC Compilation Explosion
- **Symptom:** Shader compilation stalls for 30+ seconds or fails with register/instruction limits.
- **Fixes:**
  1. Keep heavy raymarch shading at a **single call site** instead of calling shading functions
     multiple times inside branches.
  2. Bound raymarch loops using dynamic uniform breaks (`if (i >= uMarchSteps) break;`) to stop FXC
     from fully unrolling large loops.
  3. Avoid `4x` inline SSAA wrapping heavy fragment raymarchers on D3D11.

## 2. Blender 4.2 Cycles OptiX (Python 3.11)

### `ShaderNodeMix` Socket Name Collision
- **Symptom:** Linking `mix.inputs["A"]` or `mix.outputs["Result"]` connects the wrong type or
  raises errors when `data_type` is `"RGBA"` or `"VECTOR"`.
- **Cause:** Blender 4.2 exposes float, vector, and color sockets sharing the names `"A"`, `"B"`,
  and `"Result"`.
- **Fix:** Index sockets numerically:
  - `FLOAT`: Factor `inputs[0]`, A `inputs[2]`, B `inputs[3]`, Result `outputs[0]`
  - `VECTOR`: Factor `inputs[0]`, A `inputs[4]`, B `inputs[5]`, Result `outputs[1]`
  - `RGBA`: Factor `inputs[0]`, A `inputs[6]`, B `inputs[7]`, Result `outputs[2]`

### Bundled Python Dependencies
- **Symptom:** `import PIL` or `import scipy` fails inside `blender --background --python ...`.
- **Cause:** Blender uses its own embedded Python (`<blender>/4.2/python/bin/python3.11`), separate
  from system Python.
- **Fix:** Use pure NumPy separable filters inside Blender scripts when possible, or install Pillow
  into Blender's bundled Python explicitly.

### Vertex Color Artifacts vs Procedural PNG Maps
- **Symptom:** High-resolution `FLOAT_COLOR` mesh corner attributes glitch or blur on dense grids.
- **Fix:** Generate `1024x1024` `Non-Color` PNG textures with NumPy/Pillow and load them via
  `bpy.data.images.load()` for crisp veins, wear masks, and thickness maps.

### Procedural Texture and Volume Shape Traps
- **Watermelon Stripes on Jade/Stone:** `ShaderNodeTexWave(BANDS)` produces periodic vertical
  stripes. Use 3D distorted `ShaderNodeTexNoise` (`Scale=2.4, Detail=8, Distortion=1.6`) instead.
- **Smooth Geometric Smoke Cones:** Eroding a cylindrical radius mask without domain-warping
  coordinates produces a straight tornado cone. Displace `(X, Y, Z)` with large-scale 3D noise and
  gentle crosswind drift **before** computing cylindrical radius `r_len`.
- **Faceted Machined Cylinders:** Enable `p.use_smooth = True` and add an `EDGE_SPLIT` modifier
  (`split_angle = math.radians(38.0)`) after `BEVEL` modifiers.

## 3. Taichi 1.7 CUDA (`arch=ti.cuda`)

### LLVM Codegen Crash on Vector Field Atomics
- **Symptom:** `ti.atomic_add(vec_field[v, u].x, val)` inside a `ti.static` loop crashes LLVM
  codegen with `Instruction does not dominate all uses`.
- **Fix:** Declare a 3D scalar field `ti.field(ti.f32, shape=(H, W, 3))` and call
  `ti.atomic_add(field[v, u, c], val)`.

### Kernel Variable Scoping
- **Symptom:** Taichi compile error when assigning a new local variable inside an `if` / `else`
  branch.
- **Fix:** Initialize the variable to a typed default before entering the `if` block.

### MLS-MPM Fluid Pressure Sign
- **Symptom:** Particles implode or explode to NaN on the first impact step.
- **Fix:** Compressed fluid (`J < 1`) requires **positive** diagonal Cauchy stress
  (`+DT * P_VOL * 4 * INV_DX^2 * pressure * I`) to push grid velocities outward.

### Negative Coordinate Hash Seams on Spheres
- **Symptom:** Subtle grid banding on spherical clouds or terrains using `fract(p * vec2(...))`.
- **Fix:** Use a smooth continuous hash (`fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453)`)
  and verify world-to-local vector transforms when testing planet umbral shadows on tilted rings.

## 4. Mitsuba 3 CUDA Spectral Rendering

- **Variant Names:** Use `cuda_ad_mono`, `cuda_ad_rgb`, or `cuda_ad_spectral` (not `cuda_rgb`).
- **Dispersive Dielectric Workaround:** Built-in `dielectric` `int_ior` accepts a scalar. Render 25
  monochrome passes (`380-740 nm`, step `15 nm`) evaluating exact Sellmeier $n(\lambda)$ per pass,
  and integrate against CIE 1931 color matching functions to linear sRGB.

## 5. Shell, Packaging, and Cloud GPU Operations

- **Windows PowerShell 5.1:** Do not chain commands with `&&` or `||` (use `;` and inspect
  `$LASTEXITCODE`). Write Python scripts to disk and transfer via `scp` instead of nesting
  multiline quotes inside `ssh "..."`.
- **Ubuntu 24.04 PEP 668:** Pass `--break-system-packages` when installing Python packages globally
  inside disposable Linux containers.
- **RunPod Safety:** Never touch, edit, stop, or terminate unrelated user Pods. Download outputs
  after each study. If a stopped Pod's GPU slot is unavailable and you only need to retrieve files
  from `/workspace`, boot using **Start Pod using CPUs**, sync files, and terminate cleanly.

## 6. Real-Time WebGL / Three.js / WebGPU Porting Traps (Studies `#21` to `#30`)

### HDR Buffer Clamping & Tone-Mapper Bugs (`#21`)
- **8-bit Early Clamp:** `postprocessing`'s `EffectComposer` defaults to `UnsignedByteType`, clamping
  HDR peaks (`> 1.0`) before bloom and tone mapping. Always pass `frameBufferType: THREE.HalfFloatType`
  with `renderer.toneMapping = THREE.NoToneMapping`, `BloomEffect({ blendFunction: BlendFunction.ADD })`,
  and `ToneMappingMode.AGX` + `dithering = true` on the final pass.
- **Reinhard2 & `agxLook` Bugs:** `Reinhard2` missing division by `luma` squares luminance and crushes
  midtones; computing `agxLook` luma *before* `pow(v, 1.38)` skews chroma. Compute luma *after* the
  power curve.
- **FP32 `sin()` Hash Banding:** Passing pixel coordinates (`0..1280`) directly into
  `fract(sin(dot(p, ...)) * 43758.5453)` creates diagonal precision stripes in FP32. Use multiplicative
  `hash12` or Interleaved Gradient Noise (`IGN`), and apply zero-mean `sigma ~ sqrt(L)` Poisson grain
  instead of `SCREEN`-blended white noise (which lifts blacks by `+0.03`).

### BRDF Downgrades, Multi-Scatter Loss & Underwater `F0` (`#22`, `#30`)
- **`lygia` WebGL Traps:** `PLATFORM_WEBGL` silently downgrades `SPECULAR_FNC` to Blinn-Phong;
  `pbrClearCoat` misuses `dot(N, V)` for `NoH`; `henyeyGreenstein(mu)` has a `(4. + PI)` denominator
  typo. Include verified single functions (`ggx`, `smithGGXCorrelated`, `envBRDFApprox`, `gtaoMultiBounce`,
  `jointBilateral`, `untile`) instead of monolithic presets.
- **Rough Metal Darkening:** Single-scatter GGX loses `~20%` luminance on rough gold (`r = 0.95`).
  Apply Turquin/Fdez-Aguera multi-scattering `1 + F0 * (1 / E_ss - 1)`.
- **Underwater Dielectrics:** Replace air `F0 = 0.04` with water-relative
  `F0 = ((n_obj - 1.333) / (n_obj + 1.333))^2` (`~0.0035` for `n = 1.5`) to eliminate fake plastic glare.
- **Analytic IBL Energy Normalization:** Normalize hemisphere lobe integrals across roughness so rough
  metals never appear brighter than mirror metals.

### Volumetric Clouds, Ocean Meshes & Bilateral Silhouettes (`#23`, `#24`)
- **Low-Res Cloud Halos:** Compositing `0.25x–0.5x` volumetric clouds with naive bilinear interpolation
  creates staircase halos up to `0.62` peak luminance error on foreground ridges. Always apply depth-aware
  Joint Bilateral upsampling (`jointBilateral.glsl`) and at least `64–96` raymarch steps with IGN jitter.
- **Ocean Grid Aliasing & Metallic Water:** Uniform `10 m` ocean grids alias short waves; use radial
  power-law grids with camera cell-snapping, `F0 = 0.02` (`n = 1.333`), exponential Beer-Lambert depth
  absorption, and `smoothstep(0, 1.5, thickness)` shore refraction attenuation.

### Path-Tracer Bias, Blender 4.2 Cycles API & PyTorch CUDA Porting (`#25` to `#30`)
- **Path-Tracer Ground-Truth Bias:** `filterGlossyFactor = 1` and `clampIndirect = 10` erase refractive
  glass caustics; set `0` (or `50`) for reference calibration and frame at `48–52 mm` so caustic landing
  zones and background bokeh stay inside the viewport.
- **Blender 4.2 Terminator Socket Path:** Set shadow terminator offsets on
  `obj.cycles.shadow_terminator_geometry_offset` (not `obj.shadow_terminator_geometry_offset`).
- **Fluid CFL & GLSL `fract` Porting Traps:** Clamped MacCormack + Vorticity Confinement explodes to
  `NaN` when `eps_vort * dt` exceeds CFL; clamp velocity and keep `dt <= 0.6, eps_vort <= 0.45`.
  When porting GLSL to PyTorch CUDA (e.g., to bypass Taichi 1.7 LLVM-15 Driver 595 PTX alignment faults),
  never use `torch.frac(x)` for GLSL `fract(x)` — `torch.frac(-1.3) = -0.3`, breaking negative UV quadrants;
  always write `x - torch.floor(x)`.

## 7. Multi-Object, Living Organism & World-Scale Traps (Studies `#31` to `#33`)

- **Internal Fill-Light Specular Orbs Inside Translucent Organisms (`#31`):** Placing a point light inside
  a refractive jellyfish bell or translucent creature creates an artificial white specular orb on the inner
  wall. Set `light_obj.visible_glossy = False` and `light_obj.visible_transmission = False` so it illuminates
  the surrounding habitat without leaking into glass/mesoglea specular lobes.
- **Multi-Object Contact & Draped Cloth Z-Clipping (`#32`):** Draped procedural cloth (`z = 0.005 + sin(...)`)
  clips through the underlying tabletop (`z = 0`) at negative sine troughs. Shift sine terms strictly
  non-negative (`0.5 + 0.5 * sin(...)`) with `z_base >= 0.010`, and slice cut produce via clean `bmesh`
  hemispheres rather than overlapping scaled spheres and cylinders.
- **Uniform Volume Boxes Muddying World Skies (`#33`):** A uniform-density 3D fog box washes out the
  upper twilight zenith into dusty grey. Modulate `Principled Volume` density via world `Position.Z`
  (`MapRange` smoothstep from dense lake-level mist to near-zero above `50 m`) so distant mountain
  valleys gain luminous aerial perspective while the zenith stays deep cobalt.

## 8. Far-Field Anti-Collapse, Geomorphic Erosion, and Hybrid 3DGS Worlds (`#34–#35`)

- **Far-field architectural & botanical collapse (`#34`):** Bare boxes, flat roofs, and floating
  diamond leaves look like low-poly toys at `30–45 m`. Build repeating architectural grammar readable
  at `40 m+` (alternating red-sandstone corner quoins, horizontal cornices, vaulted arch voussoirs,
  recessed 6-pane mullions, individual clay barrel roof tiles, octagonal stair towers, overhead
  steel trusses), attach 6-vertex curved ovate leaves onto sinuous woody climbing stems, and use
  hyperfocal `f/11` focus so `4x` far-field proof crops remain sharp (`8.61x` gradient energy gain).
- **Periodic `sin(h)` rock strata create zebra stripes on eroded cliffs (`#35`):** High-frequency
  `sin(height * k)` bands read as repeating procedural stripes on steep faces. Use multi-octave
  aperiodic ridged granite fracture noise (`1 - abs(noise)`) modulated by hydraulic flow and aspect.
- **Pillow 11+ `Image.fromarray(uint16_arr, mode="I;16")` raises `ValueError` (`#35`):** Let Pillow
  infer `uint16` mode automatically via `Image.fromarray(h16)` without passing `mode="I;16"`.
- **Verify `4x` far-field ROI placement visually (`#35`):** Hardcoded normalized boxes can land on
  empty sky and trigger false-negative RLVR ratios (`0.78x` on sky vs `20.83x` on the actual `650 m`
  eroded twin summit). Render the hero panel at `1920x1080` and downsample cleanly with `LANCZOS` so
  the `4x` crop inspects native optical pixels rather than blocky nearest-neighbor upscales.
- **Neural/Hybrid World Splat Pipelines (`World Labs` / `YVO3D` / `LichtFeld` / `#36`):** Combine pure
  PBR modular meshes up close (`< 15 m`, avoiding mushy `splat -> mesh` conversion) with `2DGS`
  surfels (depth distortion + normal consistency loss for zero floaters), `Mip-Splatting` (exact
  CVPR 2024 training-frequency 3D smoothing `s_3d * (z_train / z)^2`—never raw `(k * focal / z)^2`,
  which injects massive multi-pixel blur—plus `0.10–0.14 px^2` 2D Mip box filter with analytic
  opacity attenuation `sqrt(det_3d / det_f)`), `Hierarchical 3DGS` spatial chunk LOD trees, and
  `Toksvig` / `LEADR` slope-variance specular AA (`dot(dFdx(N), dFdx(N)) + dot(dFdy(N), dFdy(N))`).
- **WebGL2 16-bit RG-packed heightmap contour stairs, Canvas 2D alpha premultiplication & valley mist washout (`#37`):**
  Never sample a 16-bit `RG`-packed height PNG with hardware `gl.LINEAR` (byte rollover `255 -> 0`
  creates vertical stair-step spikes); bind with `gl.NEAREST` and decode 4 `texelFetch` corners
  manually in GLSL. Never read back `RGB` channels from an `RGBA` data PNG via HTML5 `<canvas>` 2D
  `drawImage()`/`getImageData()` when `A` stores a mask (`tree_mask`): browsers premultiply `RGB * A`
  and silently zero out elevation wherever `A == 0`. Read un-premultiplied texels via a WebGL2 FBO
  `gl.readPixels()` call instead. Compute valley mist falloff from `worldPos.y` (not midpoint
  `avgY`) so tall peaks stay crisp.
- **Generic single-shader PBR hits a hard photorealism ceiling in real-time WebGL2 (`#37` vs `Chamonix Ski Sim` / `alpine-snow-shader-lab`):**
  Real-time browser hyperrealism requires decomposing terrain, material micro-optics, and creature-surface
  interaction into dedicated custom GLSL passes: nested GPU geometry clipmaps (`Losasso & Hoppe 2004`)
  with geomorphing instead of one static grid, pre-baked multi-azimuth horizon maps (`Max 1988`) plus
  Sky-View Factor AO for cobalt shadows, multi-scale rotated sastrugi normal/cavity maps (`24m/4.5m/1m`)
  with shadow-side micro-sculpting, triplanar cliff granite (`>42 deg`), 2-layer irrational-rotation
  micro-facet glints (`Yan 2014`) with `mod` coordinate wrapping, rolling `RGBA16F` toroidal deformation
  FBOs (`Barré-Brisebois 2014`) for persistent tracks/berms, and 1:1 shared snow/fog equations across
  terrain and instanced props (`spruce.frag.glsl`) so assets never look pasted onto the world.

## 9. Coupled Physics, Differentiable 2DGS, Creature IK/XPBD & Community Field Rules (`#38–#40` + X Audit)

- **MLS-MPM / PhysGaussian `E / rho` CFL explosion (`#38`):** Setting `p_mass = p_vol * 1.0` (`rho = 1`)
  with `E = 1.6e4` produces sound speed `c_s = 126.5 m/s`, exceeding explicit CFL by `>12x` at `dt = 4.5e-4`
  and driving `F_p` to `NaN` on frame 1. Calibrate `E / rho` to `dt` (`E_jelly ~ 105`, `E_snow ~ 420`,
  `dt = 2e-4`, `CFL < 0.30`), use SVD Fixed-Corotated stress `P = 2*mu*(F-R) + lam*(J-1)*J*F^{-T}` with
  clamped `S in [0.36, 2.5]`, and avoid raw `log(J)` which crashes whenever `det(F) <= 0`.
- **Differentiable 2DGS sky-pixel normal leakage (`#39`):** Normalizing GT or depth-derived normals via
  `F.normalize(n + 1e-6)` gives unit norm `1.0` on empty `(0,0,0)` sky pixels, corrupting both normal-consistency
  loss `L_n` and validation masks. Always compute foreground masks (`alpha > 0.70` and smooth depth gradient
  `|dz| < 0.22`) BEFORE adding epsilon and normalizing so silhouette jumps and sky pixels never rotate surfels.
- **AgX double-gamma washout in custom WebGL2 shaders (`#40`):** Troy Sobotka's / Benjamin Wrensch's
  `agxDefaultContrastApprox` already outputs display-referred sRGB `[0..1]`. Applying an extra
  `pow(val, vec3(1.0 / 2.2))` lifts dark forest humus (`0.08`) to `0.32` chalky pastel. Apply punchy
  contrast directly to AgX output with zero secondary gamma pass.
- **GLSL ES 3.00 inverted `smoothstep(hi, lo, x)` undefined behavior on ANGLE D3D11 (`#43`):** The
  GLSL ES 3.00 specification declares `smoothstep(edge0, edge1, x)` undefined whenever `edge0 >= edge1`.
  Always write `1.0 - smoothstep(lo, hi, x)` with `lo < hi` instead of `smoothstep(hi, lo, x)`.
- **X Community Blender 5.x & Three.js WebGPU/TSL Field Rules (2026 Audit):**
  - *Never pre-blur transmission FBOs:* Sample the background buffer sharp for glass/liquid refraction,
    apply RGB IOR dispersion, and reserve blur strictly for post-frame high-threshold (`0.9`) bloom so
    caustic edges remain sharp.
  - *Asymmetric resolution budgeting:* Keep main beauty/surface shaders at native resolution (no TAAU
    smearing on micro-waves or glints), offloading Fast GTAO (`0.5x` desktop / `0.25x` mobile) and bloom
    to reduced-resolution buffers.
  - *Blender 5.3 DLSS 4.5 Ray Reconstruction vs OIDN:* Use Ray Reconstruction for interactive camera and
    lighting blocking only (initial-sample lock-in and shader-edit lag distort roughness), and verify final
    micro-roughness with OIDN or multi-sample accumulation.
  - *Dual-interface analytic refraction & Kubelka–Munk pigments:* For layered optics (human eye, gem, thin ice),
    replace parallax hacks with true two-interface refraction, spectral Kubelka–Munk pigment layers, and
    progressive thin-lens DoF accumulation when the camera pauses.
  - *Cycles SVM loop cap:* High-step shader raymarching hits Cycles `shader is too big`; move deep loops
    to Blender 5.0 Eevee `Repeat` nodes or custom WebGL2/WebGPU `for`-loop fragment shaders.
  - *Hybrid GI & shadow maps:* Pair sub-1ms coarse VXGI cone tracing with environment-map fallback on
    voxel ray misses, and use TSL alpha-modulated shadow maps for semi-transparent smoke or foliage.

## 10. Living Ecosystems, VXGI Timing, Structural Color & Cymatics Traps (`#44–#48`)

- **Segmented sphere chains for marine/organic creatures (`#44`):** Stacking scaled spheres along a spine
  reads as a beaded caterpillar instead of a sleek organism. Loft one continuous fuselage + hydrofoil fin
  mesh and skin vertices along a uniform bone-spine array (`uSpinePos[14]`, `uSpineFwd[14]`) in the vertex
  shader for smooth sinusoidal undulation with zero segment seams.
- **Cold CUDA JIT contaminating sub-1ms VXGI build telemetry (`#45`):** Timing PyTorch 3D voxelization +
  `avg_pool3d` mipmap generation on the very first call captures `15–20 ms` of one-time kernel launch
  overhead instead of the true `< 1 ms` (`0.84 ms`) steady-state continue-mode build cost. Always run one
  warmup voxel build followed by `torch.cuda.synchronize()` before timing frames.
- **Camera `right = cross(fwd, up)` horizontal sign flip on `4x` ROI crops (`#47`):** When a camera looks
  along `+Z` with `+Y` up, `cross(+Z, +Y) = -X`, placing negative-`X` subjects on the RIGHT half of the
  image. Visually confirm subject pixel coordinates before computing `4x` inset crop rectangles.
- **Origin radial-spoke singularity in circular Faraday standing waves (`#48`):** Multiplying radial
  cosines directly by `cos(m * atan2(z, x))` creates a pinched star discontinuity at `r -> 0`. Enforce
  physical Bessel `J_m(k*r)` behavior near the center by multiplying azimuthal harmonics by an origin
  envelope (`clamp(r / r0, 0, 1)^2.2`) blended with a smooth axisymmetric `J_0` dome.
