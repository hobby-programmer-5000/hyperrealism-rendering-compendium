# Thirty-Seven-Study Empirical Recipe Catalog (`#01` to `#37`)

Summary of all 37 verified hyperrealism studies (`#01–#20` Core Physics Compendium, `#21–#30` Hyper3D
Real-Time Porting-Pitfall Lab, `#31–#35` Living Ecosystems, Multi-Object Still Life & Far-Field
Anti-Collapse Worlds, and `#36–#37` CUDA 2DGS/Mip-Splatting & Live 60 FPS WebGL2 Eroded World), with
their target engine, 4-regime A/B structure, and key visual audit fixes (`v1 -> vN`).

## Part 1: Core Multi-Scale Physics Compendium (`#01` to `#20`)

| # | Scale | Topic | Engine | 4-Regime A/B Progression | Key Audit Fix (`v1 -> vN`) |
| :---: | :---: | :--- | :--- | :--- | :--- |
| `01` | `mm` | Water Droplets on Glass | WebGL2 | Flat alpha -> Fresnel only -> Full refraction + caustics -> Macro | Contact angle rim & internal caustic focus (`v1->v3`) |
| `02` | `km` | Grand Canyon & Atmosphere | WebGL2 | Unlit strata -> Fog -> Hillaire Rayleigh/Mie/Ozone -> Golden hour | Single call-site FXC split & ozone twilight (`v1->v5`) |
| `03` | `cm` | Gullstrand Human Eye | WebGL2 | Flat disk -> No cornea -> Brown full -> Hazel full | Wet tear meniscus, corneal caustic, limbal ring (`v1->v3`) |
| `04` | `nm-cm` | Spectral Prism & Diamond Caustics | Mitsuba 3 CUDA | Scalar glass -> 3-ch RGB -> 25-wl Sellmeier -> Diamond fire | 25-wl `cuda_ad_mono` CIE integration (`v1->v3`) |
| `05` | `AU` | Schwarzschild Black Hole (+MP4) | Taichi CUDA | Flat ring -> Bending only -> Full $g^4$ Doppler -> Grazing flyby | Exact RK4 photon sphere & $g^4$ beaming (`v1->v2`) |
| `06` | `cm` | 174K MLS-MPM Fluid Crater | Taichi + OptiX | Matte clay -> Clear water -> Red wine Beer-Lambert -> Milk SSS | Fixed MLS-MPM stress sign & crown splash (`v1->v3`) |
| `07` | `km` | 64-Bounce Cumulonimbus | Blender OptiX | 1-bounce dark -> 8-bounce -> 64-bounce Nishita -> Silver lining | Dual-lobe HG phase & backlit rim (`v1->v2`) |
| `08` | `cm` | True 3D Eye & 217 Eyelashes | Blender OptiX | Plastic mesh -> Smooth eye -> Random-Walk SSS + Chiang hair -> 35-deg profile | True 3D cornea dome + 217 curved hair strands (`v1->v2`) |
| `09` | `nm-cm` | Thin-Film Soap Bubbles (+MP4) | Taichi CUDA | Clear glass -> RGB iridescence -> 31-wl Airy -> Gravity thinning | Exact 31-wl Airy OPD & Marangoni swirls (`v1->v2`) |
| `10` | `cm-m` | Velvet Sheen & Shot-Silk Drapery | Blender OptiX | Diffuse cloth -> Glossy -> Velvet microfiber sheen -> Anisotropic shot-silk | Grazing sheen tint + dual-color warp/weft (`v1`) |
| `11` | `mm-cm` | Anisotropic Metal, Patina & Forge | Blender OptiX | Isotropic -> Lathe-brushed titanium -> AO verdigris bronze -> 850-2250K steel | Radial tangent anisotropy + Planck forge glow (`v1->v2`) |
| `12` | `cm-m` | Underwater Caustics & Snell Window (+MP4) | Taichi CUDA | Flat bed -> Mono caustics -> 1.96M-photon dispersive + god-rays -> 48.6-deg TIR | 3D scalar atomic field for LLVM safety (`v1->v2`) |
| `13` | `mm-cm` | PROSPECT Backlit Leaf & Dew | Blender OptiX | Opaque diffuse -> Flat translucency -> 1024px veins + 18 dew drops -> Autumn | Replaced vertex colors with 1024px PNG maps (`v1->v5`) |
| `14` | `cm` | 3D Voronoi Brittle Glass Fracture | Blender OptiX | Intact cube -> Cracks only -> 44 shards + 125 splinters -> Cobalt/amber art glass | High-bounce internal shard refraction (`v1->v2`) |
| `15` | `cm-m` | Wet Porous Asphalt & Rain (+MP4) | Taichi CUDA | Dry matte -> Fake glossy plastic -> Jensen porosity + ripples -> 24cm grazing | Tamed neon sky overexposure to midnight contrast (`v1->v2`) |
| `16` | `mm-cm` | Glacial Ice (140 Bubbles) & Jade | Blender OptiX | Glass `1.50` -> Pure ice `1.309` -> 140 3D bubbles (`0.764` TIR) -> Imperial jade | Pulled camera back; replaced Wave stripes with 3D Noise (`v1->v2`) |
| `17` | `m` | 3D Blackbody Fire & 16-Bounce Smoke | Blender OptiX | Smoke only -> Flat orange fire -> 1050-3450K + 16-bounce smoke -> CuCl flame | Pre-radius 3D vortex warp + higher soot albedo (`v1->v3`) |
| `18` | `cm-m` | Camera Optics, Bokeh & Sensor | Blender OptiX | Pinhole sRGB clip -> 85mm f/1.2 7-blade -> Anamorphic 2x CA -> Halation + Poisson | Pure NumPy Gaussian halation & true Poisson shot noise (`v1`) |
| `19` | `mm-cm` | Surface Entropy & Leica Brassing | Blender OptiX | 0mm sharp CAD -> 1.6mm micro-bevels -> Fingerprints/dust/AO -> Exposed brass edges | Added front glass element & 38-deg EdgeSplit (`v1->v2`) |
| `20` | `1000km` | Orbital Limb, Aurora & Rings (+MP4) | Taichi CUDA | Vacuum horizon -> Rayleigh/Mie limb + cities -> 3D Aurora -> Saturnian rings + umbra | Lifted aurora to limb; aligned ring umbra basis (`v1->v3`) |

## Part 2: Hyper3D Real-Time Porting-Pitfall Lab (`#21` to `#30`)

| # | Target Module | Porting Pitfall Audited | Engine | Quantitative Proof / Telemetry | Key Audit Fix (`v1 -> vN`) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `21` | `postprocessing` / `caustic-volume` | 8-bit clamp, `SCREEN` bloom/noise, `Reinhard2` luma^2, `agxLook` pre-power `l` | Taichi CUDA | HDR peak `2386.18`; black-floor lift `+0.0299` removed; `MAE(A,C)=0.0796` | Replaced FP32 `sin()` hash with `hash12`; exact 16-stop EV ramp (`v1->v2`) |
| `22` | `lygia` / `three-gpu-pathtracer` | WebGL Blinn-Phong downgrade, `pbrClearCoat` `NoV`, single-scatter GGX, underwater `F0=0.04` | Taichi CUDA | Rough gold (`r=0.95`) Turquin multi-scatter recovery `+20.0%`; underwater `F0=0.0035` | Energy-normalized studio IBL; metallic substrate Belcour Airy (`v1->v2`) |
| `23` | `Shaders_Clouds1` / `WaterThreeJS` | Dead `g=0.85` (`0.3*c`), `(4+PI)` HG typo, low-res bilinear ridge halo (+MP4) | PyTorch CUDA | Joint Bilateral eliminates `0.6215` peak ridge halo (`MAE=0.00115`) | Switched to PyTorch CUDA 12.8; 96-step zero-slice clouds + 4x zoom inset (`v1->v2`) |
| `24` | `threejs-caustics` / `WaterThreeJS` | Metallic `fresnelBias=0.1`, 10m grid aliasing, shore seam, Snell window (+MP4) | Taichi CUDA | RGB dispersive `[1.3310, 1.3340, 1.3380]` Jacobian caustics + 48.6-deg god-rays | Verified clean on `v1` |
| `25` | `realistic-render` / `pathtracer` | LDR fill, wood `metalness=0.25`, muddy AO, `filterGlossy=1` / `clamp=10` bias | Blender OptiX | `384 spp` unbiased oracle (`blur_glossy=0, clamp=0`) restores MNEE glass caustics | Widened `82mm -> 48mm` framing to expose caustic landing zone & bokeh (`v1->v2`) |
| `26` | `pathtracer` / `fractal-glass` | Fake sine glass, single-IOR caustic, Burley SSS, grazing bump terminator | Blender OptiX | 5-band Cauchy prism chroma `1.42x`; Random-Walk jade glow; clean terminator | Used Blender 4.2 `obj.cycles.shadow_terminator_geometry_offset` (`v1`) |
| `27` | `Sky.js` / `lygia` / `SSRPass` | No-ozone muddy twilight, monochrome AO, mirror 8-bit SSR (+MP4) | PyTorch CUDA | Ozone zenith B/R ratio `+15.1%`; `gtaoMultiBounce` + roughness-cone SSR (`MAE=0.0814`) | Verified clean on `v1` |
| `28` | `caustic-volume` / `PhysicalCamera` | Semi-Lagrangian ink diffusion, unclamped TAA ghosting, symmetric DoF (+MP4) | PyTorch CUDA | MacCormack+vorticity enstrophy `3.51x`; YCoCg TAA wake ghosting `-60.1%`; 7-blade 1.65x bokeh | Caught CFL blowup (`eps_vort=1.65`); bounded to `dt=0.58, eps_vort=0.42` (`v1->v2`) |
| `29` | `caustic-volume` / `GeometryPainter` | 1-bounce laser line, 4-stop banded lava vs depth-6 Fresnel Tyndall + Planck $T^4$ (+MP4) | PyTorch CUDA | `1 -> 7 -> 20` dispersive RGB laser segments + `850-3250K` Planck $T^4$ fissures | Calibrated lava temp `6000K -> 3250K`; steepened prism entry for RGB fan (`v1->v2`) |
| `30` | `pathtracer` / `lygia` / `RoomEnv` | Lambert diffuse, zero velvet sheen, periodic tiling, grey IBL | PyTorch CUDA | Charlie velvet sheen `+38.0%`; Fujii EON sandstone `+6.6%`; `untile` + wet porosity | Replaced `torch.frac` with GLSL `x - torch.floor(x)` for negative UV quadrants (`v1->v2`) |

## Part 3: Beyond Single Objects — Living Ecosystems, Multi-Object GI & World-Building (`#31` to `#33`)

| # | Tier | Topic | Engine | Quantitative Proof / Telemetry | Key Audit Fix (`v1 -> vN`) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `31` | Living Ecosystem | Bioluminescent Jellyfish (3 Medusae) & Coral Reef | Blender OptiX | Contrast `0.5843 -> 0.8667`; cyan-blue ratio `2.064`; 3D volumetric god-rays | Disabled `visible_glossy` on internal fill light; added reef bump & tighter shafts (`v1->v2`) |
| `32` | Multi-Object GI | 14-Material Dutch Golden Age Candlelit Still Life | Blender OptiX | 14 coupled materials; dynamic spread `0.6588 -> 0.8471`; wine caustics + wax/citrus/grape SSS | Eliminated linen z-clip; clean `bmesh` 10-segment citrus cut + fine peel pores (`v1->v2`) |
| `33` | Full World (`cm->km`) | Rain-Wet Twilight Mountain Lake Shrine & Stone Quay | Blender OptiX | Unified `cm` quay -> `m` Torii/pier -> `km` 4 mountain ridges (`MAE=0.1790`) | 5-octave crags (`140x20`), 3-tier pines, height-exponential mist (`z=0..54m`), weathered bump (`v1->v2`) |
| `34` | World (`1m->42m`) | Historic Cloister, Octagonal Tower & Solarpunk Alley | Blender OptiX | `2,700+` clay roof tiles, quoins, mullions, steel trusses, `12K` woody vines/leaves (`8.61x` far-field gain) | Replaced bare wall with LichtFeld octagonal tower, curved ovate leaves on stems, puddles, `f/11` `4x` crop (`v1->v2`) |
| `35` | World (`40m->840m`) | GPU Hydraulically Eroded Alpine Massif & Spruce Valley | PyTorch CUDA + OptiX | `360,448`-droplet Beyer erosion + 32 thermal steps + `2,600` 16-whorl Alpine spruces (`20.83x` far-field gain) | Replaced zebra `sin(h)` strata with aperiodic granite fractures, 35mm river view, native 1080p `4x` 650m summit crop (`v1->v3`) |
| `36` | Neural Splat (`6m->38m`) | 2DGS Surface-Aligned Surfels & Mip-Splatting Lab (+MP4) | PyTorch 2.8 CUDA | Naive 3DGS + 340 floaters -> 2DGS zero-floater surfels -> CVPR 2024 3D+2D Mip filter (`-7.8%` shimmer) -> `4x` split proof | Fixed `s_3d` over-blur (`12.2 -> 0.09*(10/z)^2`), discrete floaters, unclamped tile radius, clean inset labels (`v1->v2`) |
| `37` | Live WebGL2 (`0.55m->840m`) | 7-Layer Custom GLSL Alpine World & Carved Snow-Track FBO | CUDA Bake + WebGL2 | Sine+cones -> Generic PBR (v2) -> 7-layer custom GLSL (6-lvl clipmap, `Max 1988` horizon+16-az SVF, 3-scale sastrugi, 22-deg triplanar granite, 2-layer glints, `RGBA16F` track FBO, 1:1 snow spruces) -> Alpenglow HDR bloom+god-rays | Fixed Canvas 2D alpha premultiplication via WebGL2 `gl.readPixels`, unified winter snow coherence & dark-pine/snow-cushion value hierarchy (`v1->v6`) |
| `38` | `cm->m` Continuum + 3DGS | PhysGaussian (CVPR 2024) MLS-MPM + 3DGS Splat Transport (+MP4) | PyTorch 2.8 CUDA | Rigid drop (`F=I`, `0.000`) -> Elastic jelly (`0.215`) -> Plastic SVD snow fracture (`0.930`) -> Elastic orb smashing plastic arch + `4x` stretched-splat zoom (`0.960`) | Fixed `E/rho` CFL NaN explosion (`E_jelly=105`, `E_snow=420`, `dt=2e-4`) and calibrated peak-impact shatter timing (`v1->v3`) |
| `39` | Multi-View Inverse 2DGS | End-to-End Differentiable 2DGS Training Lab (+MP4) | PyTorch 2.8 CUDA | Noisy SfM + 260 floaters -> Vanilla 3DGS RGB-only (`26.93 dB`, `111` floaters, `31.9 deg`) -> Regularized 2DGS `L_d + L_n` (`26.43 dB`, `13` floaters, `29.0 deg`) -> Split normal map + GT inset | Fixed sky-pixel normal leakage by computing foreground mask before `+1e-6` normalization and masking silhouette depth jumps (`v1->v2`, `-88.3%` floaters) |
| `40` | Live WebGL2 (`cm->m`) | Living Organism <-> Object: 36-Leg FABRIK Centipede + 2,400 Grass + XPBD Cloth | Interactive WebGL2 | Rigid uncoupled prop -> 36-leg 3-joint FABRIK IK + metachronal gait + Cyan LiDAR -> Full coupling (`2,400` bending grass + live `24x16` XPBD linen curtain) -> Night-forest lantern rim hero | Removed duplicate `pow(1/2.2)` after AgX display output (`mean_luma 0.63 -> 0.37..0.46`) and tuned oblique macro framing (`v1->v2`) |
