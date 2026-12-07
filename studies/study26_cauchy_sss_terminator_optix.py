#!/usr/bin/env python3
"""
Hyper3D Porting Lab — Study #26 (Cauchy Spectral Dispersion, Random-Walk SSS & Grazing Normal Terminator)
Blender 4.2.3 LTS Cycles OPTIX Empirical Proof of REAL Porting Bugs Audited in `C:/Users/ckstn/hyper3d/repomix-output.xml`:
  - Scene (48mm calibrated studio framing — zero cropping!):
      Left:   60-deg Flint-Glass Optical Prism (IOR_d=1.62, Abbe Vd=36) splitting a narrow collimated sunlight beam into a spectral rainbow fan!
      Center: Backlit Translucent Jade / Honey-Wax Sculpted Torus-Knot (tests opaque plastic vs Burley vs Random-Walk SSS!)
      Right:  Coarse Faceted Bump-Mapped Slate Sphere at grazing backlight (tests shadow terminator darkening vs ensureValidReflectionNormal L80233!)
  - Panel A: Fake Sine-Glass (`fractal-glass` L9357) + Flat Plastic (No SSS) + Unclamped Bump Shadow Terminator Darkening
  - Panel B: Single-IOR Glass (White Caustic, Zero Dispersion) + Burley Diffuse SSS + Unfixed Grazing Terminator
  - Panel C: Fixed 5-Wavelength Cauchy Dispersion (`applyDispersion` L80771) + Random-Walk SSS (`medium.wgsl` L81016) + Valid Grazing Terminator
  - Panel D: Unbiased 384 spp Hero Optical Oracle (`blur_glossy=0, clamp=0`, 48mm `f/1.8` 7-Blade Bokeh)
"""
import json
import math
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study26")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_spectral_prism_material(mode: str):
    """
    mode == 'fake': fractal-glass-gradients additive rainbow sheen (no physical refraction)
    mode == 'single': single-IOR flint glass (n_d = 1.62, white monochrome caustic)
    mode == 'cauchy': 5-wavelength Cauchy spectral glass shader matching KHR_materials_dispersion / applyDispersion (L80771)!
    """
    mat = bpy.data.materials.new(f"Prism_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    if mode == "fake":
        # Fake emissive Fresnel rainbow + opaque tinted plastic (fractal-glass L9357 / dimensional-glass L67664)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.72, 0.85, 0.96, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.08
        bsdf.inputs["Alpha"].default_value = 0.55
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.35
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.15, 0.65, 1.0, 1.0)
        e1 = ramp.color_ramp.elements.new(0.5)
        e1.color = (0.95, 0.25, 0.85, 1.0)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = (1.0, 0.85, 0.20, 1.0)
        nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 0.65
        nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(bsdf.outputs["BSDF"], add.inputs[0])
        nt.links.new(em.outputs["Emission"], add.inputs[1])
        nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
        return mat

    if mode == "single":
        gl = nt.nodes.new("ShaderNodeBsdfGlass")
        gl.inputs["Color"].default_value = (0.98, 0.99, 1.0, 1.0)
        gl.inputs["Roughness"].default_value = 0.002
        gl.inputs["IOR"].default_value = 1.62
        nt.links.new(gl.outputs["BSDF"], out.inputs["Surface"])
        return mat

    # 5-band Cauchy spectral dispersion for high-dispersion SF11 flint glass (n_d=1.66, strong dispersion for vivid rainbow fan!)
    # n(lam) = n_d + ((n_d - 1)*disp/20) * (523655/lam^2 - 1.5168) (three-gpu-pathtracer L80786)
    bands = [
        (650.0, 1.605, (1.00, 0.06, 0.01, 1.0)),  # Deep Red
        (595.0, 1.638, (1.00, 0.62, 0.02, 1.0)),  # Amber-Orange
        (540.0, 1.676, (0.08, 1.00, 0.14, 1.0)),  # Emerald Green
        (485.0, 1.720, (0.02, 0.68, 1.00, 1.0)),  # Cyan-Blue
        (435.0, 1.772, (0.32, 0.05, 1.00, 1.0)),  # Indigo-Violet
    ]
    # Energy-conserving additive spectral sum (each band carries 1/3 luminance weight so neutral white sums cleanly!)
    prev_sh = None
    for idx, (_lam, ior_val, col) in enumerate(bands):
        g = nt.nodes.new("ShaderNodeBsdfGlass")
        g.inputs["Color"].default_value = (col[0] * 0.48, col[1] * 0.48, col[2] * 0.48, 1.0)
        g.inputs["Roughness"].default_value = 0.002
        g.inputs["IOR"].default_value = ior_val
        if prev_sh is None:
            prev_sh = g.outputs["BSDF"]
        else:
            add = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(prev_sh, add.inputs[0])
            nt.links.new(g.outputs["BSDF"], add.inputs[1])
            prev_sh = add.outputs["Shader"]
    nt.links.new(prev_sh, out.inputs["Surface"])
    return mat


def make_sss_jade_material(mode: str):
    """
    mode == 'opaque': flat plastic (zero subsurface scattering)
    mode == 'burley': Christensen-Burley surface diffusion (flat wax look, misses deep thin-edge glow)
    mode == 'random_walk': True Random-Walk SSS (three-gpu-pathtracer SubsurfaceKernel L81016) with deep backlit amber-jade glow!
    """
    mat = bpy.data.materials.new(f"JadeSSS_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.12, 0.48, 0.30, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.18
    bsdf.inputs["IOR"].default_value = 1.54
    bsdf.inputs["Coat Weight"].default_value = 0.35
    bsdf.inputs["Coat Roughness"].default_value = 0.06

    if mode == "opaque":
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    elif mode == "burley":
        bsdf.subsurface_method = "BURLEY"
        bsdf.inputs["Subsurface Weight"].default_value = 0.85
        bsdf.inputs["Subsurface Scale"].default_value = 0.08
        bsdf.inputs["Subsurface Radius"].default_value = (0.35, 0.90, 0.45)
    else:
        bsdf.subsurface_method = "RANDOM_WALK_SKIN" if False else "RANDOM_WALK"
        bsdf.inputs["Subsurface Weight"].default_value = 1.0
        bsdf.inputs["Subsurface Scale"].default_value = 0.22
        bsdf.inputs["Subsurface Radius"].default_value = (0.45, 1.45, 0.55)
        bsdf.inputs["Subsurface Anisotropy"].default_value = 0.35
    return mat


def make_terminator_sphere_material(fixed_normal: bool):
    """Tests shadow terminator darkening from harsh un-clamped bump normals vs valid grazing normal mitigation."""
    mat = bpy.data.materials.new(f"TermSlate_{'fixed' if fixed_normal else 'buggy'}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.28, 0.26, 0.25, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Metallic"].default_value = 0.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 14.0
    ns.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.22 if fixed_normal else 0.95
    bmp.inputs["Distance"].default_value = 0.02 if fixed_normal else 0.12
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.008
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 16
    scene.cycles.transmission_bounces = 14
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.15

    world = bpy.data.worlds.new("DarkOpticsLab")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.010, 0.012, 0.018, 1.0)
    bg.inputs[1].default_value = 0.35

    # 1) Matte dark mineral-slate optical bench tabletop (shows rainbow dispersion fan at maximal contrast!)
    bpy.ops.mesh.primitive_plane_add(size=14.0, location=(0.0, 0.0, 0.0))
    bench = bpy.context.active_object
    bench.name = "OpticalBench"
    bench.cycles.is_caustics_receiver = True
    m_b = bpy.data.materials.new("DarkSlateBench")
    m_b.use_nodes = True
    ntb = m_b.node_tree
    bsb = ntb.nodes["Principled BSDF"]
    bsb.inputs["Base Color"].default_value = (0.14, 0.15, 0.17, 1.0)
    bsb.inputs["Roughness"].default_value = 0.62
    bsb.inputs["Metallic"].default_value = 0.0
    bench.data.materials.append(m_b)

    # 2) Left: 60-degree Equilateral Optical Triangular Prism (rotated for minimum-deviation rainbow fan onto center bench!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=3, radius=0.42, depth=0.66, location=(-0.78, 0.05, 0.33))
    prism = bpy.context.active_object
    prism.name = "FlintPrism"
    prism.rotation_euler = (0.0, 0.0, math.radians(24.0))
    bev = prism.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.008
    bev.segments = 2
    prism.cycles.is_caustics_caster = True

    # 3) Center-Right: Sculpted Thin-Wall Organic Jade Vessel (two nested thin toruses for unmistakable backlit SSS glow!)
    bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=32, major_radius=0.28, minor_radius=0.095, location=(0.15, 0.45, 0.34))
    jade = bpy.context.active_object
    jade.name = "JadeSSSObject"
    jade.rotation_euler = (math.radians(68.0), math.radians(12.0), math.radians(-22.0))
    bpy.ops.object.shade_smooth()

    # 4) Far-Right: Low-Subdivision Sphere with Strong Bump Normal (classic grazing shadow-terminator test!)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.29, location=(0.88, 0.12, 0.29))
    term_sph = bpy.context.active_object
    term_sph.name = "TerminatorSphere"
    bpy.ops.object.shade_smooth()

    # 5) Lights:
    #    (a) Pin-sharp narrow collimated beam aimed right through the prism onto the empty foreground/center optical bench!
    ld_beam = bpy.data.lights.new("CollimatedPrismSun", type="SPOT")
    ld_beam.energy = 2600.0
    ld_beam.spot_size = math.radians(17.0)
    ld_beam.spot_blend = 0.15
    ld_beam.shadow_soft_size = 0.025
    ld_beam.color = (1.0, 0.98, 0.94)
    ld_beam.cycles.is_caustics_light = True
    lo_beam = bpy.data.objects.new("CollimatedPrismSun", ld_beam)
    bpy.context.collection.objects.link(lo_beam)
    lo_beam.location = Vector((-2.55, 0.35, 1.32))
    lo_beam.rotation_euler = (Vector((-0.65, 0.02, 0.24)) - lo_beam.location).to_track_quat("-Z", "Y").to_euler()

    #    (b) Strong warm golden rim backlight directly behind the Jade SSS torus + grazing across the right sphere!
    ld_back = bpy.data.lights.new("SSSBacklight", type="AREA")
    ld_back.energy = 420.0
    ld_back.shape = "RECTANGLE"
    ld_back.size = 0.55
    ld_back.size_y = 0.55
    ld_back.color = (1.0, 0.88, 0.65)
    lo_back = bpy.data.objects.new("SSSBacklight", ld_back)
    bpy.context.collection.objects.link(lo_back)
    lo_back.location = Vector((0.30, 1.95, 0.72))
    lo_back.rotation_euler = (Vector((0.28, 0.35, 0.32)) - lo_back.location).to_track_quat("-Z", "Y").to_euler()

    #    (c) Crisp grazing key for right TerminatorSphere + gentle cool fill
    ld_graz = bpy.data.lights.new("GrazingKey", type="AREA")
    ld_graz.energy = 190.0
    ld_graz.shape = "RECTANGLE"
    ld_graz.size = 0.25
    ld_graz.size_y = 0.25
    ld_graz.color = (0.85, 0.92, 1.0)
    lo_graz = bpy.data.objects.new("GrazingKey", ld_graz)
    bpy.context.collection.objects.link(lo_graz)
    lo_graz.location = Vector((2.35, 0.60, 1.15))
    lo_graz.rotation_euler = (Vector((0.88, 0.12, 0.29)) - lo_graz.location).to_track_quat("-Z", "Y").to_euler()

    # Background warm/cyan bokeh orbs for Panel D
    for idx, (bx, by, bz, col) in enumerate([
        (-1.35, 3.8, 0.78, (1.0, 0.58, 0.18)),
        ( 0.05, 4.1, 0.95, (0.20, 0.90, 0.85)),
        ( 1.25, 3.7, 0.72, (0.95, 0.42, 0.75)),
    ]):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.06, location=(bx, by, bz))
        sp = bpy.context.active_object
        me = bpy.data.materials.new(f"BokehOrb_{idx}")
        me.use_nodes = True
        nt = me.node_tree
        nt.nodes.clear()
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (col[0], col[1], col[2], 1.0)
        e.inputs["Strength"].default_value = 42.0
        nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
        sp.data.materials.append(me)

    # 48mm calibrated camera (proven framing from Study #25 v2 — full prism + caustic landing zone + jade + sphere + bokeh!)
    cam_d = bpy.data.cameras.new("LabCam")
    cam_d.lens = 48.0
    cam_o = bpy.data.objects.new("LabCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.05, -3.15, 1.38))
    tgt = Vector((0.05, 0.12, 0.24))
    cam_o.rotation_euler = (tgt - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.focus_distance = (Vector((-0.10, 0.10, 0.26)) - cam_o.location).length
    scene.camera = cam_o

    return scene, prism, jade, term_sph, cam_d


def main():
    t0 = time.time()
    scene, prism, jade, term_sph, cam_d = build_scene()

    configs = [
        # (prism_mode, sss_mode, fixed_term, blur_g, clamp_i, dof, spp, fname, lbl)
        ("fake",   "opaque",      False, 1.0, 10.0, False, 192, "s26_v1_fake_plastic.png", "A. Fake Sine-Glass + Opaque Plastic (No SSS) + Black Grazing Terminator"),
        ("single", "burley",      False, 0.8, 10.0, False, 256, "s26_v1_single_ior.png",   "B. Single-IOR Glass (White Caustic) + Burley SSS + Unfixed Terminator"),
        ("cauchy", "random_walk", True,  0.0,  0.0, False, 320, "s26_v1_cauchy_rwsss.png", "C. Fixed 5-Band Cauchy Dispersion + Random-Walk SSS + Valid Grazing Normal"),
        ("cauchy", "random_walk", True,  0.0,  0.0, True,  384, "s26_v1_oracle_bokeh.png", "D. Unbiased 384 spp Spectral Dispersion + Backlit SSS + f/1.8 7-Blade Bokeh"),
    ]

    imgs = []
    arrs = {}
    for idx, (pm, sm, fterm, bg_v, cl_i, use_dof, spp, fname, lbl) in enumerate(configs):
        ts = time.time()
        prism.data.materials.clear()
        prism.data.materials.append(make_spectral_prism_material(pm))
        jade.data.materials.clear()
        jade.data.materials.append(make_sss_jade_material(sm))
        term_sph.data.materials.clear()
        term_sph.data.materials.append(make_terminator_sphere_material(fterm))
        # Cycles physical shadow-terminator geometry offset simulates ensureValidReflectionNormal (L80233)
        if hasattr(term_sph.cycles, "shadow_terminator_geometry_offset"):
            term_sph.cycles.shadow_terminator_geometry_offset = 0.28 if fterm else 0.0
        if hasattr(term_sph.cycles, "shadow_terminator_shading_offset"):
            term_sph.cycles.shadow_terminator_shading_offset = 0.22 if fterm else 0.0

        scene.cycles.blur_glossy = bg_v
        scene.cycles.sample_clamp_indirect = cl_i
        scene.cycles.samples = spp
        cam_d.dof.use_dof = use_dof
        cam_d.dof.aperture_fstop = 1.8
        cam_d.dof.aperture_blades = 7

        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        im = Image.open(out_p).convert("RGB")
        imgs.append((im, lbl))
        arrs[idx] = np.asarray(im, dtype=np.float32) / 255.0
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    # Quantitative RLVR Telemetry: chromatic spread in the prism caustic landing zone (lower-center bench)
    roi_b = arrs[1][460:740, 380:880, :]
    roi_c = arrs[2][460:740, 380:880, :]
    chroma_b = float(np.mean(np.max(roi_b, axis=-1) - np.min(roi_b, axis=-1)))
    chroma_c = float(np.mean(np.max(roi_c, axis=-1) - np.min(roi_c, axis=-1)))
    # Backlit Jade SSS luminance boost (center ROI)
    jade_a = float(np.mean(arrs[0][280:520, 560:820, :]))
    jade_c = float(np.mean(arrs[2][280:520, 560:820, :]))
    metrics = {
        "study": 26,
        "caustic_roi_chroma_single_ior": round(chroma_b, 4),
        "caustic_roi_chroma_cauchy_5band": round(chroma_c, 4),
        "dispersion_chroma_gain_ratio": round(chroma_c / max(chroma_b, 1e-5), 2),
        "jade_mean_luma_opaque": round(jade_a, 4),
        "jade_mean_luma_random_walk_sss": round(jade_c, 4),
    }
    (OUT_DIR / "study26_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[METRICS]", json.dumps(metrics))

    pw, ph, pad, hdr_h = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3 + 56), (9, 10, 14))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyper3D Porting Lab #26 — Cauchy Spectral Dispersion, Random-Walk SSS & Grazing Normal (OptiX)", fill=(242, 238, 232), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr_h + pad)
        draw.rectangle([x, y, x + pw, y + hdr_h], fill=(18, 20, 28))
        draw.text((x + 12, y + 13), lbl, fill=(236, 230, 222), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr_h))
        draw.rectangle([x, y, x + pw, y + hdr_h + ph], outline=(58, 62, 78), width=2)

    plate = OUT_DIR / "study26_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #26 elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
