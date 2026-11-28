"""Shared Blender 4.5.9 Cycles OptiX infrastructure & architectural PBR material builders for CAUSTIC v7."""
import os
import math
import bpy
import bmesh
import mathutils
import numpy as np


def init_cycles_optix(
    samples=512,
    threshold=0.005,
    width=1440,
    height=1080,
    exposure=0.0,
    look="AgX - Medium High Contrast",
    caustics_reflective=False,
    caustics_refractive=False,
    max_bounces=16,
    volume_bounces=2,
):
    """Reset scene and configure Cycles OPTIX GPU-only + AgX + 16-bit PNG output."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    gpu_found = False
    for d in prefs.devices:
        use_dev = d.type == "OPTIX"
        d.use = use_dev
        if use_dev:
            gpu_found = True
    if not gpu_found:
        raise RuntimeError("No OPTIX GPU device detected in Blender Cycles preferences!")

    sc.cycles.device = "GPU"
    sc.cycles.samples = int(samples)
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = float(threshold)
    sc.cycles.adaptive_min_samples = min(128, int(samples))
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(sc.cycles, "denoising_prefilter"):
        sc.cycles.denoising_prefilter = "ACCURATE"
    if hasattr(sc.cycles, "denoising_use_gpu"):
        sc.cycles.denoising_use_gpu = True

    sc.cycles.use_persistent_data = True
    sc.cycles.max_bounces = int(max_bounces)
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 8
    sc.cycles.transmission_bounces = 16
    sc.cycles.transparent_max_bounces = 16
    sc.cycles.volume_bounces = int(volume_bounces)
    sc.cycles.caustics_reflective = bool(caustics_reflective)
    sc.cycles.caustics_refractive = bool(caustics_refractive)
    sc.cycles.blur_glossy = 0.0
    sc.cycles.sample_clamp_direct = 0.0
    sc.cycles.sample_clamp_indirect = 12.0

    # Color management: AgX
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = look
    except Exception:
        sc.view_settings.look = "None"
    sc.view_settings.exposure = float(exposure)
    sc.view_settings.gamma = 1.0

    # Render output: 1440x1080 16-bit RGB PNG
    sc.render.resolution_x = int(width)
    sc.render.resolution_y = int(height)
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "16"
    return sc


def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    return m, nt.nodes, nt.links


def load_npy_float_image(name, npy_path, flip_y=False):
    """Load (H, W, 3) float32 linear HDR array directly into a Blender float image buffer."""
    arr = np.load(npy_path).astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if flip_y:
        arr = arr[::-1, :, :]
    h, w, c = arr.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.maximum(arr[..., :3], 0.0)
    img = bpy.data.images.new(name, width=w, height=h, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def setup_camera(name, pos, target, lens_mm=50.0, fstop=None, focus_target=None, clip_start=0.002):
    sc = bpy.context.scene
    cam_d = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam

    cam_d.clip_start = float(clip_start)
    cam_d.clip_end = 150.0
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = 36.0
    cam_d.lens = float(lens_mm)

    p = mathutils.Vector(pos)
    t = mathutils.Vector(target)
    cam.location = p
    dvec = t - p
    cam.rotation_euler = dvec.to_track_quat("-Z", "Y").to_euler()

    if fstop is not None and fstop > 0:
        cam_d.dof.use_dof = True
        ft = mathutils.Vector(focus_target) if focus_target is not None else t
        cam_d.dof.focus_distance = (ft - p).length
        cam_d.dof.aperture_fstop = float(fstop)
        cam_d.dof.aperture_blades = 7
    else:
        cam_d.dof.use_dof = False
    return cam


def _add_caustic_to_bsdf(N, L, bsdf, base_color_socket, caustic_img, uv_bounds=None, gain=1.0, use_uv=False, tint=(1.0, 1.0, 1.0)):
    """Add physical exitant caustic radiance (albedo * E / pi) into Principled BSDF Emission."""
    if caustic_img is None:
        return
    if use_uv:
        tc = N.new("ShaderNodeTexCoord")
        vec_out = tc.outputs["UV"]
    else:
        geo = N.new("ShaderNodeNewGeometry")
        sep = N.new("ShaderNodeSeparateXYZ")
        L.new(geo.outputs["Position"], sep.inputs["Vector"])
        # uv_bounds = (x0, x1, y0, y1, plane_mode) where plane_mode: 'XY' or 'XZ'
        x0, x1, y0, y1 = uv_bounds[:4]
        mode = uv_bounds[4] if len(uv_bounds) > 4 else "XY"

        map_u = N.new("ShaderNodeMapRange")
        map_u.clamp = False
        map_u.inputs["From Min"].default_value = float(x0)
        map_u.inputs["From Max"].default_value = float(x1)
        map_u.inputs["To Min"].default_value = 0.0
        map_u.inputs["To Max"].default_value = 1.0
        L.new(sep.outputs["X"], map_u.inputs["Value"])

        map_v = N.new("ShaderNodeMapRange")
        map_v.clamp = False
        map_v.inputs["From Min"].default_value = float(y0)
        map_v.inputs["From Max"].default_value = float(y1)
        map_v.inputs["To Min"].default_value = 0.0
        map_v.inputs["To Max"].default_value = 1.0
        L.new(sep.outputs["Y" if mode == "XY" else "Z"], map_v.inputs["Value"])

        comb = N.new("ShaderNodeCombineXYZ")
        L.new(map_u.outputs["Result"], comb.inputs["X"])
        L.new(map_v.outputs["Result"], comb.inputs["Y"])
        vec_out = comb.outputs["Vector"]

    tex = N.new("ShaderNodeTexImage")
    tex.image = caustic_img
    tex.extension = "CLIP"
    tex.interpolation = "Cubic"
    L.new(vec_out, tex.inputs["Vector"])

    # Multiply irradiance by surface albedo * tint / pi
    mul_alb = N.new("ShaderNodeMix")
    mul_alb.data_type = "RGBA"
    mul_alb.blend_type = "MULTIPLY"
    mul_alb.inputs["Factor"].default_value = 1.0
    if base_color_socket is not None:
        L.new(base_color_socket, mul_alb.inputs[6])
    else:
        mul_alb.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
    L.new(tex.outputs["Color"], mul_alb.inputs[7])

    mul_tint = N.new("ShaderNodeMix")
    mul_tint.data_type = "RGBA"
    mul_tint.blend_type = "MULTIPLY"
    mul_tint.inputs["Factor"].default_value = 1.0
    L.new(mul_alb.outputs[2], mul_tint.inputs[6])
    mul_tint.inputs[7].default_value = (tint[0], tint[1], tint[2], 1.0)

    L.new(mul_tint.outputs[2], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = float(gain) / math.pi


def make_pale_oak_mat(
    name="pale_oak",
    grain_y=0.18,
    contrast=0.65,
    caustic_img=None,
    uv_bounds=None,
    caustic_gain=1.0,
    caustic_tint=(1.0, 0.90, 0.72),
):
    """European quarter-sawn pale oak: natural honey-beige grain, crisp pores, satin clearcoat."""
    m, N, L = new_mat(name)
    P = N["Principled BSDF"]
    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs["Vector"])

    # Wavy growth rings stretched along Y
    cw = N.new("ShaderNodeCombineXYZ")
    mx = N.new("ShaderNodeMath"); mx.operation = "MULTIPLY"; mx.inputs[1].default_value = 1.0
    my = N.new("ShaderNodeMath"); my.operation = "MULTIPLY"; my.inputs[1].default_value = float(grain_y)
    L.new(sep.outputs["X"], mx.inputs[0]); L.new(mx.outputs[0], cw.inputs["X"])
    L.new(sep.outputs["Y"], my.inputs[0]); L.new(my.outputs[0], cw.inputs["Y"])

    wave = N.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.inputs["Scale"].default_value = 11.5
    wave.inputs["Distortion"].default_value = 8.5
    wave.inputs["Detail"].default_value = 4.0
    wave.inputs["Detail Scale"].default_value = 2.0
    wave.inputs["Detail Roughness"].default_value = 0.65
    L.new(cw.outputs["Vector"], wave.inputs["Vector"])

    # Fine longitudinal fibres
    cf = N.new("ShaderNodeCombineXYZ")
    fx = N.new("ShaderNodeMath"); fx.operation = "MULTIPLY"; fx.inputs[1].default_value = 820.0
    fy = N.new("ShaderNodeMath"); fy.operation = "MULTIPLY"; fy.inputs[1].default_value = 48.0
    L.new(sep.outputs["X"], fx.inputs[0]); L.new(fx.outputs[0], cf.inputs["X"])
    L.new(sep.outputs["Y"], fy.inputs[0]); L.new(fy.outputs[0], cf.inputs["Y"])
    noi = N.new("ShaderNodeTexNoise")
    noi.inputs["Scale"].default_value = 1.0
    noi.inputs["Detail"].default_value = 8.0
    noi.inputs["Roughness"].default_value = 0.55
    L.new(cf.outputs["Vector"], noi.inputs["Vector"])

    # Delicate oak pores
    cp = N.new("ShaderNodeCombineXYZ")
    px_ = N.new("ShaderNodeMath"); px_.operation = "MULTIPLY"; px_.inputs[1].default_value = 1800.0
    py_ = N.new("ShaderNodeMath"); py_.operation = "MULTIPLY"; py_.inputs[1].default_value = 220.0
    L.new(sep.outputs["X"], px_.inputs[0]); L.new(px_.outputs[0], cp.inputs["X"])
    L.new(sep.outputs["Y"], py_.inputs[0]); L.new(py_.outputs[0], cp.inputs["Y"])
    por = N.new("ShaderNodeTexNoise")
    por.inputs["Scale"].default_value = 1.0
    por.inputs["Detail"].default_value = 2.0
    L.new(cp.outputs["Vector"], por.inputs["Vector"])

    prm = N.new("ShaderNodeMapRange")
    prm.inputs["From Min"].default_value = 0.62
    prm.inputs["From Max"].default_value = 0.70
    prm.inputs["To Min"].default_value = 0.0
    prm.inputs["To Max"].default_value = 1.0
    L.new(por.outputs["Fac"], prm.inputs["Value"])

    mix = N.new("ShaderNodeMix"); mix.data_type = "FLOAT"; mix.inputs["Factor"].default_value = 0.42
    L.new(wave.outputs["Fac"], mix.inputs[2])
    L.new(noi.outputs["Fac"], mix.inputs[3])

    ramp = N.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    mid = (0.34, 0.24, 0.15)
    def _wc(c):
        return tuple(m + (x - m) * contrast for x, m in zip(c, mid)) + (1.0,)
    cr.elements[0].position = 0.20; cr.elements[0].color = _wc((0.20, 0.13, 0.075))
    cr.elements[1].position = 0.85; cr.elements[1].color = _wc((0.52, 0.39, 0.25))
    e = cr.elements.new(0.50); e.color = _wc((0.36, 0.25, 0.155))
    L.new(mix.outputs[0], ramp.inputs["Fac"])

    darken = N.new("ShaderNodeMix"); darken.data_type = "RGBA"; darken.blend_type = "MULTIPLY"
    L.new(prm.outputs["Result"], darken.inputs[0])
    L.new(ramp.outputs["Color"], darken.inputs[6])
    darken.inputs[7].default_value = (0.58, 0.50, 0.44, 1.0)

    # Subtle roughness variation from fibres
    rmap = N.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.2
    rmap.inputs["From Max"].default_value = 0.8
    rmap.inputs["To Min"].default_value = 0.36
    rmap.inputs["To Max"].default_value = 0.54
    L.new(noi.outputs["Fac"], rmap.inputs["Value"])
    L.new(rmap.outputs["Result"], P.inputs["Roughness"])

    P.inputs["Coat Weight"].default_value = 0.28
    P.inputs["Coat Roughness"].default_value = 0.26
    P.inputs["Coat IOR"].default_value = 1.50

    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.10
    bump.inputs["Distance"].default_value = 0.00025
    L.new(noi.outputs["Fac"], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], P.inputs["Normal"])
    L.new(darken.outputs[2], P.inputs["Base Color"])

    if caustic_img is not None:
        _add_caustic_to_bsdf(
            N, L, P, darken.outputs[2], caustic_img,
            uv_bounds=uv_bounds, gain=caustic_gain, use_uv=False, tint=caustic_tint
        )
    return m


def make_artisan_porcelain_mat(
    name="artisan_porcelain",
    caustic_img=None,
    caustic_gain=1.0,
    caustic_tint=(1.0, 0.88, 0.68),
    base_rgb=(0.88, 0.86, 0.82),
):
    """Glossy handmade ivory porcelain with subtle glaze micro-undulation & optional 32-bit HDR interior caustic."""
    m, N, L = new_mat(name)
    P = N["Principled BSDF"]
    P.inputs["Base Color"].default_value = (*base_rgb, 1.0)
    P.inputs["Subsurface Weight"].default_value = 0.25
    P.inputs["Subsurface Radius"].default_value = (1.0, 0.78, 0.58)
    P.inputs["Subsurface Scale"].default_value = 0.00035
    P.inputs["Roughness"].default_value = 0.38
    P.inputs["Coat Weight"].default_value = 1.0
    P.inputs["Coat Roughness"].default_value = 0.022
    P.inputs["Coat IOR"].default_value = 1.50

    # Extremely subtle handmade ceramic throwing rings / glaze ripple
    geo = N.new("ShaderNodeNewGeometry")
    noi = N.new("ShaderNodeTexNoise")
    noi.inputs["Scale"].default_value = 42.0
    noi.inputs["Detail"].default_value = 3.0
    noi.inputs["Roughness"].default_value = 0.4
    L.new(geo.outputs["Position"], noi.inputs["Vector"])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.015
    bump.inputs["Distance"].default_value = 0.0002
    L.new(noi.outputs["Fac"], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], P.inputs["Normal"])

    if caustic_img is not None:
        col_node = N.new("ShaderNodeRGB")
        col_node.outputs[0].default_value = (*base_rgb, 1.0)
        _add_caustic_to_bsdf(
            N, L, P, col_node.outputs[0], caustic_img,
            gain=caustic_gain, use_uv=True, tint=caustic_tint
        )
    return m


def make_travertine_mat(
    name="travertine",
    tile_size=0.40,
    grout_w=0.004,
    caustic_img=None,
    uv_bounds=None,
    caustic_gain=1.0,
    caustic_tint=(1.0, 1.0, 1.0),
    is_wall=False,
    lane_x=None,
):
    """Warm Mediterranean honed limestone / travertine slabs with subtle veins, mortar joints & optional caustics."""
    m, N, L = new_mat(name)
    P = N["Principled BSDF"]

    geo = N.new("ShaderNodeNewGeometry")
    brick = N.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.offset_frequency = 2
    brick.squash = 1.0
    brick.inputs["Scale"].default_value = 1.0 / float(tile_size)
    brick.inputs["Mortar Size"].default_value = float(grout_w) / float(tile_size)
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Bias"].default_value = 0.0
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.0 if is_wall else 1.0
    brick.inputs["Color1"].default_value = (0.76, 0.72, 0.64, 1.0)
    brick.inputs["Color2"].default_value = (0.66, 0.62, 0.54, 1.0)
    brick.inputs["Mortar"].default_value = (0.38, 0.36, 0.33, 1.0)

    if is_wall:
        # Project onto YZ or XZ for wall slabs
        sep = N.new("ShaderNodeSeparateXYZ")
        L.new(geo.outputs["Position"], sep.inputs["Vector"])
        comb = N.new("ShaderNodeCombineXYZ")
        # Use X+Y as horizontal coordinate so any wall orientation gets clean tiling
        add_xy = N.new("ShaderNodeMath"); add_xy.operation = "ADD"
        L.new(sep.outputs["X"], add_xy.inputs[0])
        L.new(sep.outputs["Y"], add_xy.inputs[1])
        L.new(add_xy.outputs[0], comb.inputs["X"])
        L.new(sep.outputs["Z"], comb.inputs["Y"])
        L.new(comb.outputs["Vector"], brick.inputs["Vector"])
    else:
        L.new(geo.outputs["Position"], brick.inputs["Vector"])

    # Sedimentary travertine veining
    noi = N.new("ShaderNodeTexNoise")
    noi.inputs["Scale"].default_value = 3.2
    noi.inputs["Detail"].default_value = 6.0
    noi.inputs["Roughness"].default_value = 0.62
    noi.inputs["Distortion"].default_value = 1.1
    L.new(geo.outputs["Position"], noi.inputs["Vector"])

    vein_mix = N.new("ShaderNodeMix"); vein_mix.data_type = "RGBA"; vein_mix.blend_type = "OVERLAY"
    vein_mix.inputs["Factor"].default_value = 0.18
    L.new(brick.outputs["Color"], vein_mix.inputs[6])
    L.new(noi.outputs["Color"], vein_mix.inputs[7])
    col_out = vein_mix.outputs[2]

    # Subtle architectural dark limestone inlay line if requested
    if lane_x is not None:
        sep2 = N.new("ShaderNodeSeparateXYZ")
        L.new(geo.outputs["Position"], sep2.inputs["Vector"])
        sub = N.new("ShaderNodeMath"); sub.operation = "SUBTRACT"
        L.new(sep2.outputs["X"], sub.inputs[0]); sub.inputs[1].default_value = float(lane_x)
        absv = N.new("ShaderNodeMath"); absv.operation = "ABSOLUTE"
        L.new(sub.outputs[0], absv.inputs[0])
        mask = N.new("ShaderNodeMapRange")
        mask.inputs["From Min"].default_value = 0.115
        mask.inputs["From Max"].default_value = 0.125
        mask.inputs["To Min"].default_value = 1.0
        mask.inputs["To Max"].default_value = 0.0
        L.new(absv.outputs[0], mask.inputs["Value"])
        lmix = N.new("ShaderNodeMix"); lmix.data_type = "RGBA"
        L.new(mask.outputs["Result"], lmix.inputs["Factor"])
        L.new(col_out, lmix.inputs[6])
        lmix.inputs[7].default_value = (0.16, 0.21, 0.22, 1.0)
        col_out = lmix.outputs[2]

    L.new(col_out, P.inputs["Base Color"])
    P.inputs["Roughness"].default_value = 0.48

    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.002
    L.new(noi.outputs["Fac"], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], P.inputs["Normal"])

    if caustic_img is not None:
        _add_caustic_to_bsdf(
            N, L, P, col_out, caustic_img,
            uv_bounds=uv_bounds, gain=caustic_gain, use_uv=False, tint=caustic_tint
        )
    return m


def make_lime_plaster_mat(
    name="lime_plaster",
    base_rgb=(0.64, 0.60, 0.55),
    caustic_img=None,
    uv_bounds=None,
    caustic_gain=1.0,
    caustic_tint=(1.0, 1.0, 1.0),
    use_uv=False,
):
    """Hand-troweled warm architectural lime plaster with subtle mineral texture."""
    m, N, L = new_mat(name)
    P = N["Principled BSDF"]
    geo = N.new("ShaderNodeNewGeometry")

    noi1 = N.new("ShaderNodeTexNoise")
    noi1.inputs["Scale"].default_value = 4.5
    noi1.inputs["Detail"].default_value = 6.0
    noi1.inputs["Roughness"].default_value = 0.65
    L.new(geo.outputs["Position"], noi1.inputs["Vector"])

    noi2 = N.new("ShaderNodeTexNoise")
    noi2.inputs["Scale"].default_value = 55.0
    noi2.inputs["Detail"].default_value = 4.0
    L.new(geo.outputs["Position"], noi2.inputs["Vector"])

    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (base_rgb[0] * 0.82, base_rgb[1] * 0.82, base_rgb[2] * 0.82, 1.0)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (min(1.0, base_rgb[0] * 1.12), min(1.0, base_rgb[1] * 1.12), min(1.0, base_rgb[2] * 1.12), 1.0)
    L.new(noi1.outputs["Fac"], ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], P.inputs["Base Color"])

    rmap = N.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.2
    rmap.inputs["From Max"].default_value = 0.8
    rmap.inputs["To Min"].default_value = 0.68
    rmap.inputs["To Max"].default_value = 0.88
    L.new(noi1.outputs["Fac"], rmap.inputs["Value"])
    L.new(rmap.outputs["Result"], P.inputs["Roughness"])

    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.0015
    L.new(noi2.outputs["Fac"], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], P.inputs["Normal"])

    if caustic_img is not None:
        _add_caustic_to_bsdf(
            N, L, P, ramp.outputs["Color"], caustic_img,
            uv_bounds=uv_bounds, gain=caustic_gain, use_uv=use_uv, tint=caustic_tint
        )
    return m


def make_dark_basalt_mat(
    name="dark_basalt",
    base_rgb=(0.065, 0.068, 0.072),
    caustic_img=None,
    caustic_gain=1.0,
    use_uv=True,
    uv_bounds=None,
):
    """Honed dark architectural basalt with crisp mineral grain & optional optical caustic projection."""
    m, N, L = new_mat(name)
    P = N["Principled BSDF"]
    geo = N.new("ShaderNodeNewGeometry")

    noi = N.new("ShaderNodeTexNoise")
    noi.inputs["Scale"].default_value = 900.0
    noi.inputs["Detail"].default_value = 6.0
    noi.inputs["Roughness"].default_value = 0.65
    L.new(geo.outputs["Position"], noi.inputs["Vector"])

    vor = N.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 1800.0
    L.new(geo.outputs["Position"], vor.inputs["Vector"])

    mixf = N.new("ShaderNodeMix"); mixf.data_type = "FLOAT"; mixf.inputs["Factor"].default_value = 0.35
    L.new(noi.outputs["Fac"], mixf.inputs[2])
    L.new(vor.outputs["Distance"], mixf.inputs[3])

    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (base_rgb[0] * 0.72, base_rgb[1] * 0.72, base_rgb[2] * 0.72, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (base_rgb[0] * 1.45, base_rgb[1] * 1.45, base_rgb[2] * 1.45, 1.0)
    L.new(mixf.outputs[0], ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], P.inputs["Base Color"])

    rmap = N.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.2
    rmap.inputs["From Max"].default_value = 0.8
    rmap.inputs["To Min"].default_value = 0.28
    rmap.inputs["To Max"].default_value = 0.46
    L.new(noi.outputs["Fac"], rmap.inputs["Value"])
    L.new(rmap.outputs["Result"], P.inputs["Roughness"])

    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.00015
    L.new(mixf.outputs[0], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], P.inputs["Normal"])

    if caustic_img is not None:
        _add_caustic_to_bsdf(
            N, L, P, ramp.outputs["Color"], caustic_img,
            uv_bounds=uv_bounds, gain=caustic_gain, use_uv=use_uv, tint=(1.0, 1.0, 1.0)
        )
    return m


def add_tyndall_volume_box(
    name="tyndall_vol",
    location=(0.0, 0.0, 0.5),
    scale=(2.0, 2.0, 1.5),
    density=0.015,
    anisotropy=0.62,
    scatter_color=(1.0, 0.96, 0.90),
    dust_noise_scale=2.5,
):
    """Create bounded atmospheric volume box. Clears Density Attribute explicitly per LIT-006."""
    sc = bpy.context.scene
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = scale

    m, N, L = new_mat(name + "_mat")
    N.remove(N["Principled BSDF"])
    pv = N.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*scatter_color, 1.0)
    pv.inputs["Anisotropy"].default_value = float(anisotropy)
    if "Density Attribute" in pv.inputs:
        pv.inputs["Density Attribute"].default_value = ""
    if "Temperature Attribute" in pv.inputs:
        pv.inputs["Temperature Attribute"].default_value = ""

    if dust_noise_scale > 0:
        geo = N.new("ShaderNodeNewGeometry")
        noi = N.new("ShaderNodeTexNoise")
        noi.inputs["Scale"].default_value = float(dust_noise_scale)
        noi.inputs["Detail"].default_value = 2.0
        L.new(geo.outputs["Position"], noi.inputs["Vector"])
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.25
        mr.inputs["From Max"].default_value = 0.78
        mr.inputs["To Min"].default_value = float(density) * 0.45
        mr.inputs["To Max"].default_value = float(density) * 1.45
        L.new(noi.outputs["Fac"], mr.inputs["Value"])
        L.new(mr.outputs["Result"], pv.inputs["Density"])
    else:
        pv.inputs["Density"].default_value = float(density)

    L.new(pv.outputs["Volume"], N["Material Output"].inputs["Volume"])
    ob.data.materials.append(m)
    return ob
