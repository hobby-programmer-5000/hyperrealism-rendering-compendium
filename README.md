# Hyperrealism Rendering Compendium

Physically based hyperrealism study guide, 30 empirically audited A/B rendering studies (`#01` to `#20`
Core Physics Compendium spanning `380 nm` thin-film interference to `100,000+ km` planetary rings, plus
`#21` to `#30` Hyper3D Real-Time Porting-Pitfall Lab), 10 CUDA physics animations, 3 live WebGL2
browser studies, and a reusable `hyperrealism-rendering` agent skill.

![Study #16 Glacial Ice and Study #20 Orbital Aurora Preview](docs/studies/plates/study16_ab_comparison.png)

## Live GitHub Pages Directories

GitHub Pages serves the `docs/` tree as separate category portals under one domain:

| Directory URL | Contents |
| :--- | :--- |
| [`/`](https://hobby-programmer-5000.github.io/hyperrealism-rendering-compendium/) | Main compendium portal linking all sections |
| [`/guide/`](https://hobby-programmer-5000.github.io/hyperrealism-rendering-compendium/guide/) | Master Study Guide (48 verified primary sources, WCAG AAA static HTML) |
| [`/webgl/`](https://hobby-programmer-5000.github.io/hyperrealism-rendering-compendium/webgl/) | Interactive Real-Time WebGL2 Trilogy (Studies `#01` to `#03`, playable in browser) |
| [`/studies/`](https://hobby-programmer-5000.github.io/hyperrealism-rendering-compendium/studies/) | Full 30-Study `2x2` A/B verification gallery (20 Core + 10 Hyper3D Porting Lab) and 10 HTML5 CUDA MP4 animations |
| [`/skill/`](https://hobby-programmer-5000.github.io/hyperrealism-rendering-compendium/skill/) | `hyperrealism-rendering` agent skill installation and CLI reference |

## Repository Layout

```text
hyperrealism-rendering-compendium/
├── docs/                                # GitHub Pages root
│   ├── index.html                       # Main portal
│   ├── guide/index.html                 # 48-source Master Study Guide
│   ├── webgl/                           # Live interactive WebGL2 studies (#01-#03)
│   ├── studies/                         # 30-Study gallery, 2x2 plates, and 10 MP4 videos
│   └── skill/index.html                 # Skill documentation page
├── studies/                             # 27 RTX 4090 Python scripts (Mitsuba, Taichi, PyTorch CUDA, Blender OptiX)
├── skill/hyperrealism-rendering/        # Reusable Antigravity skill + uv CLI + references
├── CONTRIBUTORS.md                      # Explicit human and AI role division
├── LICENSE                              # Dual-license index
├── LICENSE-MIT                          # MIT License (code, shaders, skill)
└── LICENSE-CC-BY-4.0                    # CC BY 4.0 (guide, rendered plates, videos)
```

## Thirty-Study Coverage (`#01` to `#30`)

| Wave | Studies | Scales & Domains | Engines |
| :--- | :---: | :--- | :--- |
| Local WebGL2 | `#01` to `#03` | Water droplets (`mm`), Grand Canyon atmosphere (`km`), Gullstrand human eye (`cm`) | Interactive WebGL2 |
| Wave 1 | `#04` to `#08` | 25-wl Sellmeier caustics, Schwarzschild black hole (+MP4), 174K MLS-MPM fluid, 64-bounce clouds, 3D eye + 217 eyelashes | Mitsuba 3, Taichi CUDA, Blender 4.2 OptiX |
| Wave 2 | `#09` to `#11` | 31-wl Airy soap bubbles (+MP4), velvet & shot-silk cloth, brushed titanium / bronze patina / blackbody steel | Taichi CUDA, Blender 4.2 OptiX |
| Wave 3 | `#12` to `#14` | 1.96M-photon underwater caustics & Snell window (+MP4), PROSPECT backlit leaf & dew, 3D Voronoi glass fracture | Taichi CUDA, Blender 4.2 OptiX |
| Wave 4 | `#15` to `#17` | Jensen wet porous asphalt & rain ripples (+MP4), glacial ice (140 3D bubbles) & jade, blackbody fire & 16-bounce smoke | Taichi CUDA, Blender 4.2 OptiX |
| Wave 5 | `#18` to `#20` | Camera optics / anamorphic bokeh / halation / Poisson shot noise, micro-bevels & Leica brassing, 3D aurora & Saturnian rings (+MP4) | Blender 4.2 OptiX, Taichi CUDA |
| Porting Lab I | `#21` to `#25` | `postprocessing` 8-bit HDR/AgX/Poisson traps, `lygia` WebGL/Turquin GGX/underwater `F0`, bilateral cloud halos (+MP4), ocean grid aliasing & Snell god-rays (+MP4), path-tracer `filterGlossy`/`clampIndirect` oracle | Taichi CUDA, PyTorch CUDA, Blender 4.2 OptiX |
| Porting Lab II | `#26` to `#28` | 5-band Cauchy dispersion / Random-Walk SSS / grazing terminator, stratospheric ozone Chappuis / `gtaoMultiBounce` / roughness SSR (+MP4), MacCormack vorticity ink / YCoCg TAA / 7-blade anamorphic bokeh (+MP4) | Blender 4.2 OptiX, PyTorch CUDA |
| Porting Lab III | `#29` to `#30` | Depth-6 recursive Fresnel dispersive laser Tyndall tree & Planck $T^4$ lava fissures (+MP4), Fujii EON / Charlie velvet sheen / stochastic `untile` / wet porosity | PyTorch CUDA |

## Installing the `hyperrealism-rendering` Skill

Copy `skill/hyperrealism-rendering/` into your global Antigravity skills directory (`~/.gemini/config/skills/hyperrealism-rendering/`) or project directory (`.agents/skills/hyperrealism-rendering/`), then verify the CLI with `uv`:

```bash
uv run skill/hyperrealism-rendering/scripts/hyperrealism_cli.py physics --topic sellmeier --wavelength-nm 486.1 --output physics.json
uv run skill/hyperrealism-rendering/scripts/hyperrealism_cli.py route --domain "glacial ice with trapped air bubbles" --scale mm --realtime no --output route.json
```

## Contributors and License

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for the division of responsibilities between
`HobbyProgrammer5000` and `Antigravity (Gemini)`.

- **Code, Shaders, HTML, and Skill CLI:** [MIT License](LICENSE-MIT)
- **Research Guide, Rendered Plates, and MP4 Videos:** [CC BY 4.0](LICENSE-CC-BY-4.0)
