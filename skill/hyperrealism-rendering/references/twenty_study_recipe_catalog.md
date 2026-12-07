# Twenty-Study Empirical Recipe Catalog

Summary of all 20 verified hyperrealism studies (`#01` to `#20`) spanning `380 nm` to `100,000+ km`,
with their target engine, 4-regime A/B structure, and key visual audit fixes (`v1 -> vN`).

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
