#!/usr/bin/env python3
"""
Hyperrealism Study #17 (m Pyrodynamics & Volumetric Combustion) — RunPod RTX 4090 Blender 4.2 Cycles OPTIX
3D Buoyant Turbulent Fire Plume, Planckian Soot Blackbody Emission (1100K-3400K) & 16-Bounce Self-Illuminated Dark Smoke!
  - True 3D heterogeneous volumetric plume sculpted by multi-scale upward-advected curl turbulence
  - Physical separation of hot incandescent fuel core (bottom/center) -> cooling carbonaceous dark soot smoke (upper/outer)
  - Cycles OptiX traces 16 volumetric bounces so the roaring fire core PHYSICALLY illuminates the billowing dark smoke from inside!
  - 4 Scientific A/B Regimes (256 spp OptiX + OIDN + AgX):
    A. Dense Carbonaceous Smoke Plume Only (No Combustion Emission — External Lighting Only)
    B. Flat Orange Game-Engine Fire (Uniform Orange Emission, Zero Smoke Self-Illumination)
    C. Full Planckian Blackbody Fire (1100K-3400K Soot Incandescence + 16-Bounce Illuminated Dark Smoke Plume!)
    D. Chemical Spectroscopy Flame (Ionized Copper-Chloride Blue-Emerald Core -> Golden Soot Tips + Lit Ash Smoke!)
"""
import math
import time
from pathlib import Path

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/workspace/outputs/study17")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 256
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.012
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 24
    scene.cycles.volume_bounces = 16
    scene.cycles.volume_step_rate = 0.28
    scene.cycles.volume_max_steps = 640

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.35

    world = bpy.data.worlds.new("NightForge")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.008, 0.010, 0.016, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.35

    # Rough charred concrete ground & brazier ring beneath the fire (catches blazing flickering fire illumination!)
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0, 0, 0))
    floor = bpy.context.active_object
    mf = bpy.data.materials.new("CharredGround")
    mf.use_nodes = True
    ntf = mf.node_tree
    bsdf_f = ntf.nodes["Principled BSDF"]
    bsdf_f.inputs["Base Color"].default_value = (0.055, 0.052, 0.050, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.58
    nf = ntf.nodes.new("ShaderNodeTexNoise"); nf.inputs["Scale"].default_value = 14.0; nf.inputs["Detail"].default_value = 10.0
    bf = ntf.nodes.new("ShaderNodeBump"); bf.inputs["Strength"].default_value = 0.35
    ntf.links.new(nf.outputs["Fac"], bf.inputs["Height"])
    ntf.links.new(bf.outputs["Normal"], bsdf_f.inputs["Normal"])
    floor.data.materials.append(mf)

    # Heavy forged iron brazier firebowl + 6 crisscrossing charred logs + glowing cracked ember bed + 36 rising sparks!
    bpy.ops.mesh.primitive_torus_add(major_radius=0.72, minor_radius=0.14, location=(0, 0, 0.14))
    brazier = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    mb = bpy.data.materials.new("ForgedIron")
    mb.use_nodes = True
    mb.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.04, 0.038, 0.042, 1.0)
    mb.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.88
    mb.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.40
    brazier.data.materials.append(mb)

    # Charred firewood logs with glowing red-hot ember cracks
    m_log = bpy.data.materials.new("CharredLog")
    m_log.use_nodes = True
    ntl = m_log.node_tree
    bsdf_l = ntl.nodes["Principled BSDF"]
    bsdf_l.inputs["Base Color"].default_value = (0.015, 0.012, 0.010, 1.0)
    bsdf_l.inputs["Roughness"].default_value = 0.92
    tcl = ntl.nodes.new("ShaderNodeTexCoord")
    nl = ntl.nodes.new("ShaderNodeTexNoise"); nl.inputs["Scale"].default_value = 18.0; nl.inputs["Detail"].default_value = 12.0
    ntl.links.new(tcl.outputs["Object"], nl.inputs["Vector"])
    bl = ntl.nodes.new("ShaderNodeBump"); bl.inputs["Strength"].default_value = 0.65
    ntl.links.new(nl.outputs["Fac"], bl.inputs["Height"])
    ntl.links.new(bl.outputs["Normal"], bsdf_l.inputs["Normal"])
    vl = ntl.nodes.new("ShaderNodeTexVoronoi"); vl.feature = "DISTANCE_TO_EDGE"; vl.inputs["Scale"].default_value = 24.0
    ntl.links.new(tcl.outputs["Object"], vl.inputs["Vector"])
    rl = ntl.nodes.new("ShaderNodeValToRGB")
    rl.color_ramp.elements[0].position = 0.0; rl.color_ramp.elements[0].color = (1.0, 0.18, 0.01, 1.0)
    rl.color_ramp.elements[1].position = 0.042; rl.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    ntl.links.new(vl.outputs["Distance"], rl.inputs["Fac"])
    # Mask ember glow strictly to the hot central core (r < 0.42) so outer log ends stay realistic black char!
    g_len = ntl.nodes.new("ShaderNodeVectorMath"); g_len.operation = "LENGTH"
    ntl.links.new(tcl.outputs["Generated"], g_len.inputs[0])
    # Use world Position distance from fire center (0,0,0.22)
    geom = ntl.nodes.new("ShaderNodeNewGeometry")
    d_cen = ntl.nodes.new("ShaderNodeVectorMath"); d_cen.operation = "DISTANCE"
    d_cen.inputs[1].default_value = (0.0, 0.0, 0.22)
    ntl.links.new(geom.outputs["Position"], d_cen.inputs[0])
    core_m = ntl.nodes.new("ShaderNodeMapRange")
    core_m.inputs["From Min"].default_value = 0.22; core_m.inputs["From Max"].default_value = 0.56
    core_m.inputs["To Min"].default_value = 1.0; core_m.inputs["To Max"].default_value = 0.0
    core_m.clamp = True
    ntl.links.new(d_cen.outputs["Value"], core_m.inputs["Value"])
    em_mix = ntl.nodes.new("ShaderNodeMix"); em_mix.data_type = "RGBA"
    ntl.links.new(core_m.outputs["Result"], em_mix.inputs[0])
    em_mix.inputs[6].default_value = (0.0, 0.0, 0.0, 1.0)
    ntl.links.new(rl.outputs["Color"], em_mix.inputs[7])
    ntl.links.new(em_mix.outputs[2], bsdf_l.inputs["Emission Color"])
    bsdf_l.inputs["Emission Strength"].default_value = 7.5

    for k in range(6):
        ang = k * (math.pi / 3.0) + 0.25
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.095, depth=1.12,
                                            location=(0.18 * math.cos(ang), 0.18 * math.sin(ang), 0.30),
                                            rotation=(math.radians(66.0), 0.0, ang + math.pi * 0.5))
        log = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        log.data.materials.append(m_log)

    # Glowing coal ember bed inside brazier
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.58, location=(0, 0, 0.08))
    coals = bpy.context.active_object
    coals.scale = (1.0, 1.0, 0.28)
    bpy.ops.object.shade_smooth()
    coals.data.materials.append(m_log)

    # 36 tiny pinpoint glowing amber ember sparks drifting upward around the roaring fire!
    m_spark = bpy.data.materials.new("EmberSpark")
    m_spark.use_nodes = True
    bsdf_sp = m_spark.node_tree.nodes["Principled BSDF"]
    bsdf_sp.inputs["Base Color"].default_value = (1.0, 0.35, 0.03, 1.0)
    bsdf_sp.inputs["Emission Color"].default_value = (1.0, 0.26, 0.02, 1.0)
    bsdf_sp.inputs["Emission Strength"].default_value = 28.0
    sparks = []
    for si in range(36):
        a = si * 2.39996
        rad = 0.16 + 0.65 * ((si * 17 % 36) / 36.0)
        zz = 0.65 + 2.75 * ((si * 11 % 36) / 36.0)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.0065,
                                             location=(rad * math.cos(a) - 0.16 * (zz / 3.0), rad * math.sin(a), zz))
        sp = bpy.context.active_object
        sp.scale = (0.65, 0.65, 2.2)
        sp.data.materials.append(m_spark)
        sparks.append(sp)

    # 3D Volumetric Combustion Domain Box (from brazier z=0.1 up to billowing smoke z=4.1!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 2.05))
    vol_box = bpy.context.active_object
    vol_box.name = "CombustionPlume"
    vol_box.scale = (3.4, 3.4, 4.0)

    # Strong cool moonlight rim + subtle side rim (reveals sculpted billowing 3D carbonaceous smoke in Panels A, C, D!)
    ld = bpy.data.lights.new("MoonRim", type="AREA")
    ld.energy = 1450.0
    ld.size = 2.8
    ld.color = (0.70, 0.84, 1.0)
    lo = bpy.data.objects.new("MoonRim", ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector((-3.4, 2.2, 4.6))
    lo.rotation_euler = (Vector((0, 0, 2.0)) - lo.location).to_track_quat("-Z", "Y").to_euler()

    ld2 = bpy.data.lights.new("SmokeSideRim", type="AREA")
    ld2.energy = 620.0
    ld2.size = 2.2
    ld2.color = (0.82, 0.88, 1.0)
    lo2 = bpy.data.objects.new("SmokeSideRim", ld2)
    bpy.context.collection.objects.link(lo2)
    lo2.location = Vector((3.8, -1.2, 3.8))
    lo2.rotation_euler = (Vector((0, 0, 1.8)) - lo2.location).to_track_quat("-Z", "Y").to_euler()

    cam_d = bpy.data.cameras.new("FireCam")
    cam_d.lens = 50.0
    cam_o = bpy.data.objects.new("FireCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.0, -6.1, 1.75))
    d = Vector((0.0, 0.0, 1.55)) - cam_o.location
    cam_o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_o

    return scene, vol_box, sparks, m_log, m_spark


def make_pyro_material(mode: str):
    mat = bpy.data.materials.new(f"Pyro_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Object coords are in [-0.5, +0.5]^3! Map Z from [-0.5..+0.5] -> height h in [0..1]
    sep0 = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep0.inputs["Vector"])

    h_map = nt.nodes.new("ShaderNodeMapRange")
    h_map.inputs["From Min"].default_value = -0.48
    h_map.inputs["From Max"].default_value = 0.48
    h_map.clamp = True
    nt.links.new(sep0.outputs["Z"], h_map.inputs["Value"])

    # Macro 3D buoyant vortex displacement BEFORE radial distance -> breaks straight cone into wild turbulent fire tongues!
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 3.2
    n_macro.inputs["Detail"].default_value = 10.0
    n_macro.inputs["Roughness"].default_value = 0.68
    n_macro.inputs["Distortion"].default_value = 1.65
    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])

    # Center macro noise around (-0.5, -0.5, -0.5) and scale amplitude strongly by height h
    n_cent = nt.nodes.new("ShaderNodeVectorMath"); n_cent.operation = "ADD"
    n_cent.inputs[1].default_value = (-0.5, -0.5, -0.5)
    nt.links.new(n_macro.outputs["Color"], n_cent.inputs[0])

    disp_amp = nt.nodes.new("ShaderNodeMath"); disp_amp.operation = "MULTIPLY_ADD"
    disp_amp.inputs[1].default_value = 0.72
    disp_amp.inputs[2].default_value = 0.16
    nt.links.new(h_map.outputs["Result"], disp_amp.inputs[0])

    n_disp = nt.nodes.new("ShaderNodeVectorMath"); n_disp.operation = "SCALE"
    nt.links.new(n_cent.outputs["Vector"], n_disp.inputs[0])
    nt.links.new(disp_amp.outputs["Value"], n_disp.inputs["Scale"])

    # Subtle gentle crosswind drift to the right as smoke rises (breaks vertical symmetry!)
    wind_x = nt.nodes.new("ShaderNodeMath"); wind_x.operation = "MULTIPLY"
    wind_x.inputs[1].default_value = -0.14
    nt.links.new(h_map.outputs["Result"], wind_x.inputs[0])
    wind_v = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(wind_x.outputs["Value"], wind_v.inputs["X"])

    p_wind = nt.nodes.new("ShaderNodeVectorMath"); p_wind.operation = "ADD"
    nt.links.new(tc.outputs["Object"], p_wind.inputs[0])
    nt.links.new(wind_v.outputs["Vector"], p_wind.inputs[1])

    p_warped = nt.nodes.new("ShaderNodeVectorMath"); p_warped.operation = "ADD"
    nt.links.new(p_wind.outputs["Vector"], p_warped.inputs[0])
    nt.links.new(n_disp.outputs["Vector"], p_warped.inputs[1])

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(p_warped.outputs["Vector"], sep.inputs["Vector"])

    # Displaced cylindrical horizontal radius r_len (now undulating organically with 3D buoyant vortices!)
    comb_xy = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb_xy.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb_xy.inputs["Y"])
    r_len = nt.nodes.new("ShaderNodeVectorMath"); r_len.operation = "LENGTH"
    nt.links.new(comb_xy.outputs["Vector"], r_len.inputs[0])

    # Buoyant 3D turbulent domain warp (stretches eddies upward like real rising convection flames!)
    scale_vec = nt.nodes.new("ShaderNodeVectorMath"); scale_vec.operation = "MULTIPLY"
    scale_vec.inputs[1].default_value = (1.65, 1.65, 0.70)
    nt.links.new(p_warped.outputs["Vector"], scale_vec.inputs[0])

    n_warp = nt.nodes.new("ShaderNodeTexNoise")
    n_warp.inputs["Scale"].default_value = 4.6
    n_warp.inputs["Detail"].default_value = 14.0
    n_warp.inputs["Roughness"].default_value = 0.72
    n_warp.inputs["Distortion"].default_value = 2.1
    nt.links.new(scale_vec.outputs["Vector"], n_warp.inputs["Vector"])

    mix_w = nt.nodes.new("ShaderNodeMix"); mix_w.data_type = "VECTOR"
    mix_w.inputs[0].default_value = 0.56
    nt.links.new(scale_vec.outputs["Vector"], mix_w.inputs[4])
    nt.links.new(n_warp.outputs["Color"], mix_w.inputs[5])

    n_billow = nt.nodes.new("ShaderNodeTexNoise")
    n_billow.inputs["Scale"].default_value = 7.4
    n_billow.inputs["Detail"].default_value = 15.0
    n_billow.inputs["Roughness"].default_value = 0.72
    n_billow.inputs["Distortion"].default_value = 1.4
    nt.links.new(mix_w.outputs[1], n_billow.inputs["Vector"])

    # 1) SMOKE PLUME ENVELOPE: sparse around roaring lower fire core, billowing into chunky cauliflower soot puffs above!
    r_smoke_lim = nt.nodes.new("ShaderNodeMath"); r_smoke_lim.operation = "MULTIPLY_ADD"
    r_smoke_lim.inputs[1].default_value = 0.28
    r_smoke_lim.inputs[2].default_value = 0.16
    nt.links.new(h_map.outputs["Result"], r_smoke_lim.inputs[0])

    r_norm_s = nt.nodes.new("ShaderNodeMath"); r_norm_s.operation = "DIVIDE"
    nt.links.new(r_len.outputs["Value"], r_norm_s.inputs[0])
    nt.links.new(r_smoke_lim.outputs["Value"], r_norm_s.inputs[1])

    smoke_rad = nt.nodes.new("ShaderNodeMapRange")
    smoke_rad.inputs["From Min"].default_value = 0.15
    smoke_rad.inputs["From Max"].default_value = 1.05
    smoke_rad.inputs["To Min"].default_value = 1.0
    smoke_rad.inputs["To Max"].default_value = 0.0
    smoke_rad.clamp = True
    nt.links.new(r_norm_s.outputs["Value"], smoke_rad.inputs["Value"])

    # Ramp smoke in above the base flame (except in smoke_only where it fills from the brazier!)
    h_bot_in = nt.nodes.new("ShaderNodeMapRange")
    h_bot_in.inputs["From Min"].default_value = 0.02 if mode == "smoke_only" else 0.14
    h_bot_in.inputs["From Max"].default_value = 0.16 if mode == "smoke_only" else 0.42
    h_bot_in.inputs["To Min"].default_value = 0.15 if mode == "smoke_only" else 0.12
    h_bot_in.inputs["To Max"].default_value = 1.0
    h_bot_in.clamp = True
    nt.links.new(h_map.outputs["Result"], h_bot_in.inputs["Value"])

    h_top_fade = nt.nodes.new("ShaderNodeMapRange")
    h_top_fade.inputs["From Min"].default_value = 0.68
    h_top_fade.inputs["From Max"].default_value = 0.98
    h_top_fade.inputs["To Min"].default_value = 1.0
    h_top_fade.inputs["To Max"].default_value = 0.0
    h_top_fade.clamp = True
    nt.links.new(h_map.outputs["Result"], h_top_fade.inputs["Value"])

    s_env0 = nt.nodes.new("ShaderNodeMath"); s_env0.operation = "MULTIPLY"
    nt.links.new(smoke_rad.outputs["Result"], s_env0.inputs[0])
    nt.links.new(h_top_fade.outputs["Result"], s_env0.inputs[1])

    s_env = nt.nodes.new("ShaderNodeMath"); s_env.operation = "MULTIPLY"
    nt.links.new(s_env0.outputs["Value"], s_env.inputs[0])
    nt.links.new(h_bot_in.outputs["Result"], s_env.inputs[1])

    # Deep sculptural cauliflower erosion (carves holes & billowing lobes right through the silhouette!)
    s_erode = nt.nodes.new("ShaderNodeMath"); s_erode.operation = "SUBTRACT"
    nt.links.new(s_env.outputs["Value"], s_erode.inputs[0])
    s_n_mul = nt.nodes.new("ShaderNodeMath"); s_n_mul.operation = "MULTIPLY"
    s_n_mul.inputs[1].default_value = 1.15
    nt.links.new(n_billow.outputs["Fac"], s_n_mul.inputs[0])
    nt.links.new(s_n_mul.outputs["Value"], s_erode.inputs[1])

    smoke_dens = nt.nodes.new("ShaderNodeMapRange")
    smoke_dens.inputs["From Min"].default_value = -0.04
    smoke_dens.inputs["From Max"].default_value = 0.22
    smoke_dens.inputs["To Min"].default_value = 0.0
    smoke_dens.inputs["To Max"].default_value = 0.0 if mode == "flat_fire" else 16.5
    smoke_dens.clamp = True
    nt.links.new(s_erode.outputs["Value"], smoke_dens.inputs["Value"])

    # 2) COMBUSTION FLAME CORE ENVELOPE: concentrated in lower 55% of plume, tapering into sharp licking turbulent flame tongues!
    f_h = nt.nodes.new("ShaderNodeMapRange")
    f_h.inputs["From Min"].default_value = 0.03
    f_h.inputs["From Max"].default_value = 0.68
    f_h.inputs["To Min"].default_value = 1.0
    f_h.inputs["To Max"].default_value = 0.0
    f_h.clamp = True
    nt.links.new(h_map.outputs["Result"], f_h.inputs["Value"])

    f_r = nt.nodes.new("ShaderNodeMapRange")
    f_r.inputs["From Min"].default_value = 0.03
    f_r.inputs["From Max"].default_value = 0.30
    f_r.inputs["To Min"].default_value = 1.0
    f_r.inputs["To Max"].default_value = 0.0
    f_r.clamp = True
    nt.links.new(r_len.outputs["Value"], f_r.inputs["Value"])

    f_core = nt.nodes.new("ShaderNodeMath"); f_core.operation = "MULTIPLY"
    nt.links.new(f_h.outputs["Result"], f_core.inputs[0])
    nt.links.new(f_r.outputs["Result"], f_core.inputs[1])

    # Carve licking turbulent flame tongues with strong high-contrast curl noise!
    f_turb = nt.nodes.new("ShaderNodeMath"); f_turb.operation = "SUBTRACT"
    nt.links.new(f_core.outputs["Value"], f_turb.inputs[0])
    f_nm = nt.nodes.new("ShaderNodeMath"); f_nm.operation = "MULTIPLY"
    f_nm.inputs[1].default_value = 1.08
    nt.links.new(n_billow.outputs["Fac"], f_nm.inputs[0])
    nt.links.new(f_nm.outputs["Value"], f_turb.inputs[1])

    flame_mask = nt.nodes.new("ShaderNodeMapRange")
    flame_mask.inputs["From Min"].default_value = 0.06
    flame_mask.inputs["From Max"].default_value = 0.26
    flame_mask.inputs["To Min"].default_value = 0.0
    flame_mask.inputs["To Max"].default_value = 1.0
    flame_mask.clamp = True
    nt.links.new(f_turb.outputs["Value"], flame_mask.inputs["Value"])

    # Configure Principled Volume scattering & combustion emission!
    pv.inputs["Color"].default_value = (0.42, 0.40, 0.39, 1.0)  # Warm ash-grey soot scattering albedo so 16-bounce firelight & moonlight sculpt smoke billows!
    pv.inputs["Anisotropy"].default_value = 0.55
    nt.links.new(smoke_dens.outputs["Result"], pv.inputs["Density"])

    if mode == "smoke_only":
        pv.inputs["Blackbody Intensity"].default_value = 0.0
        pv.inputs["Emission Strength"].default_value = 0.0
    elif mode == "flat_fire":
        # Fake uniform flat orange game-engine fire (NO blackbody gradient, NO dark smoke scattering!)
        pv.inputs["Emission Color"].default_value = (1.0, 0.24, 0.02, 1.0)
        em_m = nt.nodes.new("ShaderNodeMath"); em_m.operation = "MULTIPLY"
        em_m.inputs[1].default_value = 18.0
        nt.links.new(flame_mask.outputs["Result"], em_m.inputs[0])
        nt.links.new(em_m.outputs["Value"], pv.inputs["Emission Strength"])
    elif mode == "blackbody_fire":
        # EXACT PLANCKIAN BLACKBODY SOOT INCANDESCENCE (1100K deep crimson tips -> 3400K roaring white-gold core!)
        # + 16-BOUNCE SELF-ILLUMINATION OF SURROUNDING DARK BILLOWING SMOKE!
        temp_m = nt.nodes.new("ShaderNodeMapRange")
        temp_m.inputs["From Min"].default_value = 0.02
        temp_m.inputs["From Max"].default_value = 0.85
        temp_m.inputs["To Min"].default_value = 1050.0
        temp_m.inputs["To Max"].default_value = 3450.0
        temp_m.clamp = True
        nt.links.new(flame_mask.outputs["Result"], temp_m.inputs["Value"])

        bb = nt.nodes.new("ShaderNodeBlackbody")
        nt.links.new(temp_m.outputs["Result"], bb.inputs["Temperature"])
        nt.links.new(bb.outputs["Color"], pv.inputs["Emission Color"])

        # Stefan-Boltzmann power curve for luminous glowing flame core!
        em_p = nt.nodes.new("ShaderNodeMath"); em_p.operation = "POWER"
        em_p.inputs[1].default_value = 2.0
        nt.links.new(flame_mask.outputs["Result"], em_p.inputs[0])
        em_s = nt.nodes.new("ShaderNodeMath"); em_s.operation = "MULTIPLY"
        em_s.inputs[1].default_value = 135.0
        nt.links.new(em_p.outputs["Value"], em_s.inputs[0])
        nt.links.new(em_s.outputs["Value"], pv.inputs["Emission Strength"])
    else:
        # Mode D: Ionized Copper-Chloride (CuCl) Chemical Spectroscopy Flame (Blue-Emerald Core -> Amber Tips!)
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        cr = ramp.color_ramp
        cr.elements[0].position = 0.05; cr.elements[0].color = (0.95, 0.22, 0.01, 1.0)  # Cooling golden-orange soot tips
        e1 = cr.elements.new(0.32); e1.color = (0.04, 0.92, 0.42, 1.0)                  # CuCl 520nm emerald band!
        e2 = cr.elements.new(0.65); e2.color = (0.05, 0.65, 1.0, 1.0)                   # Ionized 450nm blue core!
        cr.elements[-1].position = 0.92; cr.elements[-1].color = (0.75, 0.95, 1.0, 1.0) # Hot white-cyan base!
        nt.links.new(flame_mask.outputs["Result"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], pv.inputs["Emission Color"])

        em_p = nt.nodes.new("ShaderNodeMath"); em_p.operation = "POWER"
        em_p.inputs[1].default_value = 2.0
        nt.links.new(flame_mask.outputs["Result"], em_p.inputs[0])
        em_s = nt.nodes.new("ShaderNodeMath"); em_s.operation = "MULTIPLY"
        em_s.inputs[1].default_value = 125.0
        nt.links.new(em_p.outputs["Value"], em_s.inputs[0])
        nt.links.new(em_s.outputs["Value"], pv.inputs["Emission Strength"])

    return mat


def main():
    t0 = time.time()
    scene, vol_box, sparks, m_log, m_spark = setup_scene()

    configs = [
        ("smoke_only",     0.45,  "s17_v2_smoke.png",     "A. Carbonaceous Dark Smoke Plume Only (No Combustion Emission)"),
        ("flat_fire",     -0.25,  "s17_v2_flatfire.png",  "B. Flat Orange Game-Engine Fire (No Blackbody / No Smoke Illumination)"),
        ("blackbody_fire", 0.00,  "s17_v2_blackbody.png", "C. Full 1050K-3450K Blackbody Fire + 16-Bounce Self-Lit Billowing Smoke"),
        ("copper_flame",   0.00,  "s17_v2_copper.png",    "D. Copper-Chloride (CuCl) Spectroscopy Flame + Lit Ash Smoke Plume"),
    ]

    imgs = []
    for mode, exp, fname, lbl in configs:
        ts = time.time()
        vol_box.data.materials.clear()
        vol_box.data.materials.append(make_pyro_material(mode))
        show_sparks = mode in ("blackbody_fire", "copper_flame")
        for sp in sparks:
            sp.hide_render = not show_sparks
        m_log.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 0.0 if mode == "smoke_only" else 7.5
        if mode == "copper_flame":
            m_spark.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (0.10, 0.95, 0.65, 1.0)
        else:
            m_spark.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (1.0, 0.48, 0.08, 1.0)
        scene.view_settings.exposure = exp
        out_p = OUT_DIR / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        imgs.append((Image.open(out_p).convert("RGB"), lbl))
        print(f"[OK] {fname} ({time.time()-ts:.2f}s)")

    pw, ph, pad, hdr = 960, 600, 16, 44
    canvas = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr) * 2 + pad * 3 + 56), (11, 10, 12))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        fl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        ft = fl = ImageFont.load_default()
    draw.text((pad, 14), "Hyperrealism Study #17 (m Pyrodynamics) — 3D Blackbody Fire & 16-Bounce Illuminated Smoke (OptiX)", fill=(242, 238, 236), font=ft)

    for (im, lbl), (gx, gy) in zip(imgs, [(0, 0), (1, 0), (0, 1), (1, 1)]):
        x = pad + gx * (pw + pad)
        y = 56 + pad + gy * (ph + hdr + pad)
        draw.rectangle([x, y, x + pw, y + hdr], fill=(24, 20, 22))
        draw.text((x + 12, y + 12), lbl, fill=(236, 228, 224), font=fl)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x, y + hdr))
        draw.rectangle([x, y, x + pw, y + hdr + ph], outline=(68, 56, 54), width=2)

    plate = OUT_DIR / "study17_ab_comparison.png"
    canvas.save(plate, optimize=True)
    print(f"[DONE] Study #17 total elapsed: {time.time()-t0:.2f}s -> {plate}")


if __name__ == "__main__":
    main()
