# Aesthetic Judgment, Visual Perception & Rendering Philosophy

Physical accuracy alone does not make a convincing picture. Computer graphics philosophy, visual
neuroscience, cinematography, and realist painting agree on one principle: rendering is intentional
visual depiction for human perception, not indiscriminate photon counting.

## 1. Foundational Pillars (Primary Literature)

- **Three Varieties of Realism (Ferwerda, 2003, SPIE 5007):** Separate **Physical Realism** (same
  radiometric stimulation), **Photorealism** (same human visual response), and **Functional Realism**
  (same task-relevant visual information). Select the target level before choosing bounce counts or
  expensive effects.
- **Computer Depiction (Durand, 2002, ACM NPAR):** A render is an authored picture mediated by
  intent, medium, and viewer perception. Allocate contrast and geometric density asymmetrically
  according to narrative priority.
- **Disney Principled Shading (Burley, 2012, SIGGRAPH):** Keep controls intuitive, minimal, and
  normalized `[0..1]`, and allow artists to push parameters beyond strict physical tables when the
  picture demands clearer expression.
- **Picture Formation (Sobotka, AgX):** Scene-referred linear radiance is not a picture. Use proper
  display rendering transforms (AgX) with graceful highlight desaturation and hue-path stability
  rather than hard digital clipping ("Notorious Six" neon skews).
- **Neurobiology of Value vs Color (Livingstone, 2002/2022):** The dorsal "Where" stream (depth,
  form, motion, figure-ground separation) is colorblind and driven solely by luminance contrast; the
  ventral "What" stream reads hue and identity. Establish readable 3-value luminance structure first
  ("value does all the work; color gets all the credit", Gurney 2011).
- **Statistical Material Cues (Fleming, 2014, Vision Research):** Human observers infer material
  properties from highlight shape, specular edge contrast, and luminance histograms rather than
  inverting BRDF formulas. Flat lighting makes physically accurate materials read like clay or plastic.
- **Visual Attention & Restraint (Itti & Koch, 2001; Hertzmann, 2020; Mori, 1970/2012):** Bottom-up
  salience hijacks human gaze within 300 ms. Selective omission activates realistic 3D perception
  efficiently, while pushing 95% micro-detail without coherent lighting, motion, or mood drops the
  image into the Uncanny Valley.
- **Motivated Lighting & Visual Rest (Deakins; Calahan & Birn; Brejon; Playdead GDC 2016; Block):**
  Anchor light to in-world practical or natural sources, keep fill light minimal so shadows carve
  space, preserve ~70% low-frequency Areas of Rest (*Ma*) so the 10–30% focal subject reads in 0.5 s,
  apply Gurney Gamut Masking and Hard/Soft/Lost edge control, and match visual Contrast vs Affinity
  to narrative tension.

## 2. Stage 0 Pre-Render Art-Direction Gate (Answer Before Coding)

Before writing a shader or placing lights, answer five concise questions:

1. **Realism Target:** Is this shot Physical (scientific optics), Photoreal (cinematic narrative),
   or Functional (interactive clarity)?
2. **0.5-Second Focal Read (Squint Test):** When desaturated and blurred to `64x36`, what is the
   single brightest or highest-contrast focal silhouette?
3. **70/20/10 Rest Budget:** Which 70% of the frame stays quiet (shadow, fog, broad simple planes,
   lost edges) so the 10% hero zone commands attention?
4. **Light Motivation & Gamut Mask:** What single dominant light drives the scene, and what bounded
   hue/saturation wedge unifies the palette?
5. **Explicit Suppression List:** Which tempting effects (bloom, puddles, flare, chromatic
   aberration, god-rays, micro-noise) are intentionally turned **OFF** for this scene?

## 3. Ten-Effect Appropriateness Matrix (Anti-Tech-Demo Rules)

| Effect | Activate When | Suppress When |
| :--- | :--- | :--- |
| **Chromatic Aberration** | Vintage wide-aperture cinema edge (`1-2 px` at borders) or disorientation cue | Architectural, product, scientific, or central text/face regions |
| **Anamorphic Flare / Halation** | Intense point light or sun disc enters the lens axis directly | Overcast skies, diffuse interiors, or frames without high-HDR sources |
| **Wet Floor Puddles** | Post-rain exterior story or night street needing vertical depth reflections | Dry interiors, museums, sunny midday streets used only to show off SSR |
| **Heavy Bloom** | True HDR emissives (`> 1.0`) gated by high threshold (`>= 0.90`) | Low threshold washing white walls, skin, or stone into milky haze |
| **Volumetric God-Rays** | Physical mist, dust, smoke, or turbid water pierced by directional light | Clear dry indoor rooms or unmotivated beams that flatten foreground contrast |
| **High-Freq Micro-Noise** | Close-up (`< 2 m`) hero surfaces with causal wear (touch, rain, dust) | Uniformly carpeting 100% of surfaces, destroying Areas of Rest and causing shimmer |
| **Rim / Edge Light** | Motivated backlight (window, moon, lamp) needed to separate dark silhouettes | Arbitrary 3-point plastic rim lighting on every object with no physical source |
| **Extreme Shallow DoF** | Macro (`mm-cm`) studies or tight emotional close-ups clearing background clutter | Wide `m-km` landscapes or architecture (creates unintended miniature tilt-shift look) |
| **Full-Spectrum Saturation** | Explicit dispersion or structural-color optics (prisms, bubbles, Bragg wings) | Narrative or architectural scenes needing cohesive Gamut Masking |
| **Uniform Flat Fill Light** | Technical catalogs or functional diagrams requiring shadowless inspection | Mood-driven or volumetric scenes where dark fall-off creates depth |

## 4. Deterministic Perceptual Audit (`hyperrealism_cli.py critique` v2.2)

After rendering, run `hyperrealism_cli.py critique --image <png> --intent <mode> --output critique.json`
alongside mandatory `read_file` inspection. Treat any `WARN` as a reflective prompt: confirm whether
the deviation is an intentional artistic choice (e.g., high-key minimalism or spectral physics) or an
unintended lighting/composition flaw before shipping.

- **Squint Value Structure & Fleming Specular Cues (30 pts):** Downsamples to `64x36` luma; scores
  continuous dynamic range (`p95 - p05`), flags muddy midtone traps (`> 88%` in `[0.25..0.75]`),
  weak specular catchlight headroom (`p99 - p90 < 0.025`), moody over-exposure (`mean_luma > 0.58`),
  or white highlight clipping (`> 6%`).
- **70/30 Scale-Invariant Areas of Rest (25 pts):** Evaluates an `8x8` local gradient grid against
  a scale-invariant rest threshold (`max(0.015, 0.42 * p90_tile_grad)`). Flags "CG Soup" noise
  (`rest_area_ratio < 0.32`), empty renders (`> 0.94`), or truly sterile low-contrast silhouettes
  (`p90_tile < 0.016`, or `< 0.028` when `value_range < 0.35`), without penalizing strong-contrast
  atmospheric minimalism.
- **Focal Salience Concentration (20 pts):** Checks whether the top 20% highest-energy tiles hold
  `>= 35%` of total edge energy so gaze lands decisively on a focal zone.
- **Gamut & Notorious-Six Restraint (15 pts):** Measures high-saturation coverage (`S > 0.65`) and
  clipped neon pixels (`V > 0.90` & `S > 0.75`, flagging `> 2.0%` unless `--intent spectral`).
- **Interior vs Perimeter Discipline (10 pts):** Compares interior (`76%`) contrast against extreme
  outer border (`12%`) contrast; flags distracting bright clutter trapped on frame edges (`ratio > 1.35`).
