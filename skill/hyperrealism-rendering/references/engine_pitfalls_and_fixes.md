# Engine Pitfalls and Verified Fixes

Empirical bugs encountered and resolved across 20 hyperrealism studies (`#01` to `#20`). Check the
matching engine section before writing code.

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
