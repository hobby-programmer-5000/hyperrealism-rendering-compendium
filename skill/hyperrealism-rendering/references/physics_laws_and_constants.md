# Physics Laws and Verified Optical Constants

Reference equations and measured material parameters distilled from PBRT-v4, Hillaire (2020),
Warren & Brandt (2008), Jensen et al. (1999), Jacquemoud & Baret PROSPECT, Gullstrand's schematic
eye, and Mori's uncanny valley literature.

## 1. Dielectric Refractive Indices and Base Reflectance ($F_0$)

At normal incidence from air ($n_1 \approx 1.000293$), base specular reflectance is:

$$F_0 = \left(\frac{n_2 - n_1}{n_2 + n_1}\right)^2$$

| Material | IOR ($n$, 589 nm) | $F_0$ in Air | Abbe $V_d$ | Primary Reference |
| :--- | :---: | :---: | :---: | :--- |
| Glacial Ice | `1.309` | `0.0179` | n/a | Warren & Brandt (2008) |
| Liquid Water (20 C) | `1.333` | `0.0204` | `55.7` | Standard optical table |
| Human Cornea | `1.376` | `0.0250` | n/a | Gullstrand schematic eye |
| Soft Biological Tissue / Skin | `1.38-1.41` | `0.0255-0.0289` | n/a | Measured tissue optics |
| Fused Silica | `1.458` | `0.0347` | `67.8` | Schott catalog |
| Crown Glass (N-BK7) | `1.5168` | `0.0422` | `64.17` | Schott catalog |
| Imperial Jadeite | `1.660` | `0.0616` | n/a | Gemological reference |
| High-Dispersion Flint (SF11) | `1.7847` | `0.0794` | `25.76` | Schott catalog |
| Diamond | `2.417` | `0.1719` | `55.3` | Natural diamond |

Use the exact relative refractive index for embedded inclusions:
- **Air bubble inside glacial ice:** $n_{\text{rel}} = 1.0003 / 1.309 = 0.764$, producing silvery total
  internal reflection (TIR) above critical angle $\theta_c = \arcsin(0.764) = 49.8^\circ$.
- **Underwater Snell's Window (water to air):** $\theta_c = \arcsin(1 / 1.333) = 48.6^\circ$.

## 2. Wavelength Dispersion and Thin-Film Interference

### Sellmeier Dispersion

$$n^2(\lambda) = 1 + \sum_{k=1}^{3} \frac{B_k \lambda^2}{\lambda^2 - C_k} \quad (\lambda \text{ in }\mu\text{m})$$

When a renderer lacks native dielectric dispersion, integrate 25-31 monochrome wavelengths across
`380-740 nm` weighted by CIE 1931 color matching functions and convert XYZ to linear sRGB.

### Airy Thin-Film Interference (Soap Bubbles and Oil Slicks)

For a thin dielectric film of thickness $d$ and index $n_f$ in air, optical path difference is
$\Delta = 2 n_f d \cos\theta_t$. Account for the $\pi$ phase shift at the air-to-film boundary.
Real soap films thin from top to bottom under gravity (`120 nm` silvery-violet apex to `900+ nm`
higher-order pastel base) and show Marangoni swirl bands.

## 3. Volumetrics, Atmosphere, and Combustion

### Beer-Lambert Volume Absorption

$$T(d) = \exp(-\sigma_t d)$$

- **Glacial ice** absorbs red light much faster than blue, creating an electric cyan-sapphire core
  when backlit. Add low-density forward volume scatter (`Anisotropy = 0.65-0.70`) for frozen
  micro-crystal glow.
- **Thick cumulonimbus clouds** require `32-64` volume bounces and dual-lobe Henyey-Greenstein
  phase scattering (`g1 ≈ +0.85` forward silver lining, `g2 ≈ -0.35` backscatter). Single-bounce
  volumes look dark and muddy.

### Planetary Atmosphere (Hillaire 2020)

- Rayleigh scale height: `8.0 km`, $\sigma_s \propto \lambda^{-4}$.
- Mie aerosol scale height: `1.2 km`, typical forward anisotropy $g \approx 0.76-0.85$.
- Ozone absorption peaks near `25 km` (`width = 15 km`) and creates the twilight blue band above
  the warm sunset horizon.
- Orbital Aurora Borealis emission lines stratify by altitude:
  - `95-115 km`: `427.8 nm` ionized $\text{N}_2^+$ violet bottom edge.
  - `110-210 km`: `557.7 nm` atomic oxygen $[\text{OI}]$ emerald green main curtain.
  - `200-340 km`: `630.0 nm` atomic oxygen $[\text{OI}]$ crimson upper streamers.

### Planckian Blackbody Incandescence

Use physical temperature mapping (`850 K` dull red forged steel, `1100 K` cooling soot flame tips,
`2250 K` glowing forge edge, `3450 K` white-gold combustion core) with Stefan-Boltzmann-like
nonlinear intensity scaling. Pair incandescent fire cores with `16+` volumetric bounces so emitted
light physically illuminates billowing carbonaceous smoke from underneath.

## 4. Wet Porosity, Micro-Surface Entropy, and Biological Optics

- **Jensen et al. (1999) Wet Porosity:** Water fills microscopic surface pores and lowers the
  refractive-index contrast between pore walls and interstitial air. Internal bounces increase,
  which darkens diffuse albedo and raises chroma. Flat depressions collect smooth water puddles
  (`IOR = 1.333`, roughness `0.005`) while protruding aggregate remains rough.
- **Surface Entropy ("Too Clean Looks Synthetic"):** Add `0.5-2.0 mm` physical micro-bevels to
  catch grazing rim highlights. Replace scalar roughness with spatially varying fingerprints and
  micro-scratches. Accumulate dust on upward normals (`dot(N, up)^3`), trap grime in crevice AO,
  and wear high-curvature edges through lacquer down to bare metal.
- **Biological Tissue & Botanical Leaves:**
  - Human eyes require a wet tear meniscus at the lower lid, a dark limbal ring, a recessed concave
    iris beneath a convex `n = 1.376` cornea, and Random-Walk SSS on sclera and eyelids.
  - Backlit leaves follow PROSPECT chlorophyll absorption and diffuse transmission modulated by
    reticulate vein thickness; leaf senescence shifts chlorophyll green into carotenoid gold and
    anthocyanin crimson from margins inward.

## 5. Camera Optics, Sensor Physics, and Acoustics

- **Depth of Field & Bokeh:** Match real focal length and aperture (`85mm f/1.2`). Use `7-9`
  aperture blades for polygonal bokeh or `aperture_ratio = 2.0` for vertical anamorphic oval bokeh.
- **Filmic Tone Mapping:** Use `AgX` (or Khronos PBR Neutral for color-accurate product/anatomy
  views). Avoid naive sRGB clipping, which shifts saturated orange/red highlights to flat yellow or
  white.
- **Sensor & Film Artifacts:**
  - Shot noise follows a heteroscedastic Poisson distribution ($\sigma = \sqrt{N}$, $\text{SNR} = \sqrt{N}$),
    which differs from uniform additive Gaussian noise.
  - Film halation scatters bright highlights through the emulsion base into the red-orange layer.
  - Follow the 180-degree shutter rule (`1 / (2 * fps)`, or `1/48 s` at 24 fps) for motion blur.
- **Acoustics (Cross-Modal Realism):** Reverberation time follows Sabine's equation
  $T_{60} = 0.161 \, V / A$ (room volume $V$ in $\text{m}^3$, total absorption $A$ in Sabins).
