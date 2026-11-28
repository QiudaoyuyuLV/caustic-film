"""Render Look-dev still L07 (Dalle-de-Verre Cast-Glass Chapel) in Blender 4.5.9 Cycles OptiX + AgX."""
import os
import sys
import math
import time
import bpy
import bmesh
import mathutils
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
MAPS_DIR = os.path.join(ROOT_DIR, "maps")
LOOKDEV_DIR = os.path.join(ROOT_DIR, "lookdev")
sys.path.insert(0, SRC_DIR)

import common_blender as cb

WALL_X = 0.56
SUN_EL = 18.5
SUN_AZ = -128.0
TX0, TX1, TY0, TY1 = -0.50, 0.56, -0.60, 0.70
WY0, WY1, WZ0, WZ1 = -0.55, 0.75, 0.0, 0.78


def make_cast_glass_mat(idx, abs_rgb, seed_off=0.0):
    """Sculpted kiln-cast glass slab: dual-scale hammered normal, spatial thickness absorption, & delicate specular highlight."""
    m, N, L = cb.new_mat(f"cast_glass_{idx}")
    P = N["Principled BSDF"]
    P.inputs["Base Color"].default_value = (0.98, 0.98, 0.98, 1.0)
    P.inputs["Transmission Weight"].default_value = 1.0
    P.inputs["IOR"].default_value = 1.52

    geo = N.new("ShaderNodeNewGeometry")
    # Macro kiln-hammered pillowing + micro seed ripples
    vor = N.new("ShaderNodeTexVoronoi")
    vor.feature = "SMOOTH_F1"
    vor.inputs["Scale"].default_value = 28.0
    vor.inputs["Smoothness"].default_value = 0.72
    L.new(geo.outputs["Position"], vor.inputs["Vector"])

    noi = N.new("ShaderNodeTexNoise")
    noi.inputs["Scale"].default_value = 52.0
    noi.inputs["Detail"].default_value = 4.0
    noi.inputs["Roughness"].default_value = 0.55
    L.new(geo.outputs["Position"], noi.inputs["Vector"])

    # Vary roughness subtly across glass pockets so highlights catch like hand-poured crystal
    rmap = N.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.25; rmap.inputs["From Max"].default_value = 0.75
    rmap.inputs["To Min"].default_value = 0.015; rmap.inputs["To Max"].default_value = 0.095
    L.new(noi.outputs["Fac"], rmap.inputs["Value"])
    L.new(rmap.outputs["Result"], P.inputs["Roughness"])

    mixh = N.new("ShaderNodeMix"); mixh.data_type = "FLOAT"
    mixh.inputs["Factor"].default_value = 0.35
    L.new(vor.outputs["Distance"], mixh.inputs[2])
    L.new(noi.outputs["Fac"], mixh.inputs[3])

    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.62
    bump.inputs["Distance"].default_value = 0.012
    L.new(mixh.outputs[0], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], P.inputs["Normal"])

    # Beer-Lambert Volume Absorption modulated by internal kiln thickness pockets
    ab = N.new("ShaderNodeVolumeAbsorption")
    d = max(abs_rgb) + 1e-6
    ab.inputs["Color"].default_value = (
        max(0.0, 1.0 - abs_rgb[0] / d),
        max(0.0, 1.0 - abs_rgb[1] / d),
        max(0.0, 1.0 - abs_rgb[2] / d),
        1.0,
    )
    dmul = N.new("ShaderNodeMapRange")
    dmul.inputs["From Min"].default_value = 0.0; dmul.inputs["From Max"].default_value = 1.0
    dmul.inputs["To Min"].default_value = d * 0.55; dmul.inputs["To Max"].default_value = d * 1.45
    L.new(vor.outputs["Distance"], dmul.inputs["Value"])
    L.new(dmul.outputs["Result"], ab.inputs["Density"])
    L.new(ab.outputs[0], N["Material Output"].inputs["Volume"])

    # Let Cycles shadow rays pass tinted by Beer-Lambert (so coloured Tyndall beams form in air volume!)
    tr_col = (
        math.exp(-abs_rgb[0] * 0.030),
        math.exp(-abs_rgb[1] * 0.030),
        math.exp(-abs_rgb[2] * 0.030),
    )
    lp = N.new("ShaderNodeLightPath")
    tr = N.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (*tr_col, 1.0)
    mixs = N.new("ShaderNodeMixShader")
    L.new(lp.outputs["Is Shadow Ray"], mixs.inputs["Fac"])
    L.new(P.outputs["BSDF"], mixs.inputs[1])
    L.new(tr.outputs["BSDF"], mixs.inputs[2])
    L.new(mixs.outputs["Shader"], N["Material Output"].inputs["Surface"])
    return m


def make_beveled_slab(name, cx, cy, cz, hx, hy, hz, mat, idx=0):
    """3D subdivided & organically pillowed cast-glass slab so real surface curvature refracts outdoor light."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (2.0 * hx, 2.0 * hy, 2.0 * hz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=10, use_grid_fill=True)
    for v in bm.verts:
        wx, wy, wz = v.co.x + cx, v.co.y + cy, v.co.z + cz
        # Subtle 3D cast-glass undulation & chipped edges near perimeter
        wob = (
            0.0045 * math.sin(wx * 58.0 + idx * 1.7) * math.cos(wz * 44.0 + idx * 0.9)
            + 0.0025 * math.sin(wx * 110.0 - wz * 95.0 + idx)
        )
        v.co.y += wob
        # Taper thickness slightly near perimeter edges for hand-cast lens bezel
        nx = abs(v.co.x) / max(1e-5, hx)
        nz = abs(v.co.z) / max(1e-5, hz)
        edge = max(nx, nz)
        if edge > 0.72:
            v.co.y *= 1.0 - 0.25 * ((edge - 0.72) / 0.28)
    bm.to_mesh(ob.data)
    bm.free()

    bev = ob.modifiers.new(name="Bevel", type="BEVEL")
    bev.width = 0.0020
    bev.segments = 2
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def render_L07():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.005, exposure=-0.05, look="AgX - Medium High Contrast", volume_bounces=2)

    wall_img = cb.load_npy_float_image("chapel_wall", os.path.join(MAPS_DIR, "chapel_wall_caustic.npy"))
    floor_img = cb.load_npy_float_image("chapel_floor", os.path.join(MAPS_DIR, "chapel_floor_caustic.npy"))
    slabs = np.load(os.path.join(MAPS_DIR, "chapel_slabs.npy"))

    # 1. Pale oak floor with rich jewel floor caustics
    bpy.ops.mesh.primitive_plane_add(size=2.4, location=(0.0, 0.0, 0.0))
    flr = bpy.context.active_object
    flr.name = "chapel_floor"
    flr.data.materials.append(
        cb.make_pale_oak_mat(
            "chapel_oak",
            grain_y=0.22,
            contrast=0.65,
            caustic_img=floor_img,
            uv_bounds=(TX0, TX1, TY0, TY1, "XY"),
            caustic_gain=6.8,
            caustic_tint=(1.0, 0.96, 0.90),
        )
    )

    # 2. Right hand-troweled warm lime-plaster wall at x = WALL_X receiving overlapping jewel caustics
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(WALL_X, 0.10, 0.39))
    rwall = bpy.context.active_object
    rwall.name = "chapel_right_wall"
    rwall.scale = (WY1 - WY0, WZ1 - WZ0, 1.0)
    rwall.rotation_euler = (math.radians(90.0), 0.0, math.radians(-90.0))
    # Map world Y -> U and world Z -> V cleanly via ShaderNodeNewGeometry inside custom plaster mat
    pm, pN, pL = cb.new_mat("chapel_plaster_wall")
    P = pN["Principled BSDF"]
    geo = pN.new("ShaderNodeNewGeometry")
    noi1 = pN.new("ShaderNodeTexNoise"); noi1.inputs["Scale"].default_value = 5.0; noi1.inputs["Detail"].default_value = 6.0; noi1.inputs["Roughness"].default_value = 0.65
    pL.new(geo.outputs["Position"], noi1.inputs["Vector"])
    noi2 = pN.new("ShaderNodeTexNoise"); noi2.inputs["Scale"].default_value = 48.0; noi2.inputs["Detail"].default_value = 4.0
    pL.new(geo.outputs["Position"], noi2.inputs["Vector"])
    ramp = pN.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (0.36, 0.33, 0.30, 1.0)
    ramp.color_ramp.elements[1].position = 0.80; ramp.color_ramp.elements[1].color = (0.48, 0.44, 0.40, 1.0)
    pL.new(noi1.outputs["Fac"], ramp.inputs["Fac"])
    pL.new(ramp.outputs["Color"], P.inputs["Base Color"])
    P.inputs["Roughness"].default_value = 0.78
    bump = pN.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.09; bump.inputs["Distance"].default_value = 0.0015
    pL.new(noi2.outputs["Fac"], bump.inputs["Height"]); pL.new(bump.outputs["Normal"], P.inputs["Normal"])

    sep = pN.new("ShaderNodeSeparateXYZ"); pL.new(geo.outputs["Position"], sep.inputs["Vector"])
    mu = pN.new("ShaderNodeMapRange"); mu.clamp = False; mu.inputs["From Min"].default_value = WY0; mu.inputs["From Max"].default_value = WY1; mu.inputs["To Min"].default_value = 0.0; mu.inputs["To Max"].default_value = 1.0
    mv = pN.new("ShaderNodeMapRange"); mv.clamp = False; mv.inputs["From Min"].default_value = WZ0; mv.inputs["From Max"].default_value = WZ1; mv.inputs["To Min"].default_value = 0.0; mv.inputs["To Max"].default_value = 1.0
    pL.new(sep.outputs["Y"], mu.inputs["Value"]); pL.new(sep.outputs["Z"], mv.inputs["Value"])
    comb = pN.new("ShaderNodeCombineXYZ"); pL.new(mu.outputs["Result"], comb.inputs["X"]); pL.new(mv.outputs["Result"], comb.inputs["Y"])
    tex = pN.new("ShaderNodeTexImage"); tex.image = wall_img; tex.extension = "CLIP"; tex.interpolation = "Cubic"
    pL.new(comb.outputs["Vector"], tex.inputs["Vector"])
    mul = pN.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs["Factor"].default_value = 1.0
    pL.new(ramp.outputs["Color"], mul.inputs[6]); pL.new(tex.outputs["Color"], mul.inputs[7])
    pL.new(mul.outputs[2], P.inputs["Emission Color"])
    P.inputs["Emission Strength"].default_value = 5.4 / math.pi
    rwall.data.materials.append(pm)

    # 3. Recessed architectural limestone window embrasure at y = -0.52 (blocks all stray light except through glass slabs)
    stone_mat = cb.make_lime_plaster_mat("chapel_stone_embrasure", base_rgb=(0.34, 0.31, 0.28))
    def add_box(name, loc, scale, mat):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        b = bpy.context.active_object
        b.name = name
        b.scale = scale
        b.data.materials.append(mat)
        return b

    # Surround frame around window opening x in [-0.43, 0.03], z in [0.07, 0.61] at y = -0.52
    add_box("wall_front_left",  (-0.95, -0.52, 0.45), (1.04, 0.16, 1.40), stone_mat)
    add_box("wall_front_right", (0.45,  -0.52, 0.45), (0.84, 0.16, 1.40), stone_mat)
    add_box("wall_front_bot",   (-0.20, -0.52, 0.035), (0.50, 0.16, 0.07), stone_mat)
    add_box("wall_front_top",   (-0.20, -0.52, 0.88), (0.50, 0.16, 0.54), stone_mat)
    # Architectural horizontal transoms + vertical mullions filling ALL gaps between slabs (no blown-out white slits!)
    add_box("transom_1", (-0.20, -0.52, 0.28), (0.48, 0.07, 0.024), stone_mat)
    add_box("transom_2", (-0.20, -0.52, 0.45), (0.48, 0.07, 0.024), stone_mat)
    for mx in (-0.31, -0.20, -0.09):
        add_box(f"mullion_{mx:.2f}", (mx, -0.52, 0.175), (0.024, 0.06, 0.20), stone_mat)
    for mx in (-0.33, -0.22, -0.11):
        add_box(f"mullion2_{mx:.2f}", (mx, -0.52, 0.365), (0.024, 0.06, 0.16), stone_mat)
    for mx in (-0.30, -0.19, -0.07):
        add_box(f"mullion3_{mx:.2f}", (mx, -0.52, 0.530), (0.024, 0.06, 0.15), stone_mat)
    # Ceiling & back room shell so indirect light stays warm and atmospheric
    add_box("chapel_ceiling", (0.0, 0.10, 0.85), (2.4, 2.4, 0.08), stone_mat)
    add_box("chapel_left_wall", (-0.65, 0.10, 0.42), (0.08, 2.4, 1.0), stone_mat)

    # 4. Place all 12 curated beveled dalle-de-verre slabs inside the embrasure (muted cathedral olive/cobalt/amber/wine, never LEGO neon)
    for idx, row in enumerate(slabs):
        cx, cy, cz, hx, hy, hz, ar, ag, ab = row
        # Muted antique cathedral palette for visual depth in direct camera view
        if ag < 8.0 and ar > 40.0:  # tame emerald neon into deep antique bottle-teal
            ar, ag, ab = 92.0, 18.0, 32.0
        gmat = make_cast_glass_mat(idx, (ar * 1.9, ag * 1.9, ab * 1.9), seed_off=idx * 0.7)
        make_beveled_slab(f"glass_slab_{idx}", cx, cy, cz, hx, hy, hz, gmat, idx=idx)

    # 5. Sunlit exterior foliage/sky backdrop behind window so undulating glass refracts jewel highlights & dark organic pockets
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(-0.22, -0.92, 0.38))
    sky_p = bpy.context.active_object
    sky_p.name = "window_exterior_sky"
    sky_p.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    sm, sN, sL = cb.new_mat("ext_sky_mat")
    sN.remove(sN["Principled BSDF"])
    s_geo = sN.new("ShaderNodeNewGeometry")
    s_noi = sN.new("ShaderNodeTexNoise")
    s_noi.inputs["Scale"].default_value = 9.5
    s_noi.inputs["Detail"].default_value = 5.0
    s_noi.inputs["Distortion"].default_value = 0.6
    sL.new(s_geo.outputs["Position"], s_noi.inputs["Vector"])
    s_ramp = sN.new("ShaderNodeValToRGB")
    s_ramp.color_ramp.elements[0].position = 0.38
    s_ramp.color_ramp.elements[0].color = (0.06, 0.07, 0.06, 1.0)
    s_ramp.color_ramp.elements[1].position = 0.68
    s_ramp.color_ramp.elements[1].color = (1.6, 1.45, 1.25, 1.0)
    sL.new(s_noi.outputs["Fac"], s_ramp.inputs["Fac"])
    sem = sN.new("ShaderNodeEmission")
    sL.new(s_ramp.outputs["Color"], sem.inputs["Color"])
    sem.inputs["Strength"].default_value = 4.5
    sL.new(sem.outputs[0], sN["Material Output"].inputs["Surface"])
    sky_p.data.materials.append(sm)
    sky_p.visible_shadow = False

    # 6. Atmospheric dust volume inside the chapel room (Density Attribute cleared!)
    cb.add_tyndall_volume_box("chapel_air", location=(0.05, 0.05, 0.40), scale=(1.15, 1.15, 0.78), density=0.13, anisotropy=0.62, scatter_color=(1.0, 0.96, 0.92), dust_noise_scale=4.0)

    # 7. Low directional sun matching chapel_photons_v7.py
    el = math.radians(SUN_EL)
    az = math.radians(SUN_AZ)
    sun_vec = mathutils.Vector((math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el))).normalized()
    bpy.ops.object.light_add(type="SUN", location=(-0.5, -1.0, 0.8))
    sun = bpy.context.active_object
    sun.name = "chapel_sun"
    sun.data.energy = 8.5
    sun.data.angle = math.radians(0.6)
    sun.data.color = (1.0, 0.90, 0.76)
    sun.rotation_euler = (-sun_vec).to_track_quat("-Z", "Y").to_euler()

    # Soft dim architectural fill inside chapel so stone texture stays readable (never dead black void)
    w = bpy.data.worlds.new("chapel_world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.058, 0.054, 0.050, 1.0)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0

    # Camera looking diagonally into the room: left side shows glowing jewel glass in stone mullions,
    # center shows coloured Tyndall sunbeams in dust, right half shows tactile lime plaster wall & oak floor caustics
    cb.setup_camera("cam_L07", pos=(-0.20, 0.62, 0.28), target=(0.14, -0.14, 0.25), lens_mm=28.0, fstop=4.0, focus_target=(0.10, -0.15, 0.24))

    out_path = os.path.join(LOOKDEV_DIR, "L07_cast_glass_chapel.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L07] rendered in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    render_L07()
