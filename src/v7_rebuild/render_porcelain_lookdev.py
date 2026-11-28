"""Render Look-dev stills L02, L03, L09, L10 in Blender 4.5.9 Cycles OptiX + AgX."""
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

# Exact geometry shared with cup_photons_v7.py
ZB = 0.006
ZR = 0.052
A = 0.046
BS = 0.03
ZW = 0.020
TH = 0.0030
TEA_CLEAR = (0.35, 0.85, 1.95)


def rin(z):
    return A + BS * (z - ZB)


def uv_lathe(name, prof, steps=256, uvf=None, mats=None):
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    for (r, z) in prof:
        rings.append([
            bm.verts.new((r * math.cos(2.0 * math.pi * k / steps - math.pi), r * math.sin(2.0 * math.pi * k / steps - math.pi), z))
            for k in range(steps + 1)
        ])
    for i in range(len(rings) - 1):
        for k in range(steps):
            vs = [rings[i + 1][k], rings[i + 1][k + 1], rings[i][k + 1], rings[i][k]]
            f = bm.faces.new(vs)
            f.smooth = True
            mi = mats[i] if mats else 0
            f.material_index = mi
            if mats and mi == 0:
                f.smooth = False
            if uvf:
                for lp, kk in zip(f.loops, (k, k + 1, k + 1, k)):
                    lp[uvl].uv = uvf(lp.vert.co, mi, kk / steps)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def make_liquid_mat(name, ior, tea_abs=TEA_CLEAR):
    m, N, L = cb.new_mat(name)
    P = N["Principled BSDF"]
    P.inputs["Transmission Weight"].default_value = 1.0
    P.inputs["IOR"].default_value = float(ior)
    P.inputs["Roughness"].default_value = 0.0
    ab = N.new("ShaderNodeVolumeAbsorption")
    d = max(tea_abs) + 1e-6
    ab.inputs["Color"].default_value = (1.0 - tea_abs[0] / d, 1.0 - tea_abs[1] / d, 1.0 - tea_abs[2] / d, 1.0)
    ab.inputs["Density"].default_value = d
    L.new(ab.outputs[0], N["Material Output"].inputs["Volume"])
    return m


def build_bowl(tag="", location=(0.0, 0.0, 0.0), bot_img=None, wall_img=None, caustic_gain=18.0, caustic_tint=(1.0, 0.86, 0.60), ripple_npy=None):
    rrim = rin(ZR)
    prof = []
    mats = []
    nr = 48
    for j in range(nr + 1):
        prof.append((max(1e-6, A * j / nr), ZB))
    nz = 64
    for i in range(1, nz + 1):
        z = ZB + (ZR - ZB) * i / nz
        prof.append((rin(z), z))
    rr = TH / 2.0
    for k in range(1, 13):
        a = math.pi * k / 12.0
        prof.append((rrim + rr - rr * math.cos(a), ZR + rr * 0.65 * math.sin(a)))
    for i in range(1, 25):
        t = i / 24.0
        z = ZR - (ZR - 0.008) * t
        bulge = 0.0022 * math.sin(math.pi * t)
        prof.append((rin(z) + TH + bulge, z))
    r_foot = rin(0.008) + TH - 0.0055
    prof += [
        (r_foot, 0.0045),
        (r_foot - 0.0004, 0.0004),
        (r_foot - 0.0012, 0.0),
        (r_foot - 0.0036, 0.0),
        (r_foot - 0.0042, 0.0028),
        (1e-6, 0.0032),
    ]
    for i in range(len(prof) - 1):
        mats.append(0 if i < nr else (1 if i < nr + nz else 2))

    def uvf(co, mi, kf):
        if mi == 0:
            return ((co.x + A) / (2.0 * A), (co.y + A) / (2.0 * A))
        if mi == 1:
            return (kf, (co.z - ZB) / (ZR - ZB))
        return (0.0, 0.0)

    cup = uv_lathe("cup" + tag, prof, steps=256, uvf=uvf, mats=mats)
    cup.location = location

    mb = cb.make_artisan_porcelain_mat("inner_bot" + tag, caustic_img=bot_img, caustic_gain=caustic_gain, caustic_tint=caustic_tint)
    mw = cb.make_artisan_porcelain_mat("inner_wall" + tag, caustic_img=wall_img, caustic_gain=caustic_gain, caustic_tint=caustic_tint)
    mo = cb.make_artisan_porcelain_mat("outer_porc" + tag, caustic_img=None)
    cup.data.materials.append(mb)
    cup.data.materials.append(mw)
    cup.data.materials.append(mo)

    NR = 120
    lprof = [(max(1e-6, rin(ZW) * 0.999 * i / NR), ZW) for i in range(NR + 1)] + [
        (rin(ZB) * 0.999, ZB + 0.00005),
        (1e-6, ZB + 0.00005),
    ]
    liq = uv_lathe("liquid" + tag, lprof, steps=256, mats=[0] * NR + [1, 1])
    liq.location = location
    liq.data.materials.append(make_liquid_mat("liq_air" + tag, 1.333))
    liq.data.materials.append(make_liquid_mat("liq_por" + tag, 1.333 / 1.50))

    if ripple_npy and os.path.exists(ripple_npy):
        hf = np.load(ripple_npy)
        nh = hf.shape[0]
        GR = 0.058
        for v in liq.data.vertices:
            if abs(v.co.z - ZW) < 1e-4:
                gu = (v.co.x + GR) / (2.0 * GR) * (nh - 1)
                gv = (v.co.y + GR) / (2.0 * GR) * (nh - 1)
                if 0.0 <= gu < nh - 1 and 0.0 <= gv < nh - 1:
                    iu, iv = int(gu), int(gv)
                    fu, fv = gu - iu, gv - iv
                    dz = (hf[iv, iu] * (1.0 - fu) + hf[iv, iu + 1] * fu) * (1.0 - fv) + (hf[iv + 1, iu] * (1.0 - fu) + hf[iv + 1, iu + 1] * fu) * fv
                    v.co.z += float(dz)
        liq.data.update()

    return cup, liq


def build_room_lighting(sun_elev=26.0, sun_azim=160.0, sun_energy=4.6, sun_color=(1.0, 0.82, 0.58), sky_fill=16.0, with_window_shadow=True, back_wall_y=0.75):
    sc = bpy.context.scene
    e = math.radians(sun_elev)
    a = math.radians(sun_azim)
    sun_vec = mathutils.Vector((math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)))

    bpy.ops.object.light_add(type="SUN", location=(0.0, -2.0, 2.0))
    sun = bpy.context.active_object
    sun.name = "sun_key"
    sun.data.energy = float(sun_energy)
    sun.data.angle = math.radians(0.53)
    sun.data.color = sun_color
    sun.rotation_euler = (-sun_vec).to_track_quat("-Z", "Y").to_euler()

    # Soft cool sky portal fill from left-front window side
    bpy.ops.object.light_add(type="AREA", location=(-0.55, -0.55, 0.65))
    fill = bpy.context.active_object
    fill.name = "sky_fill"
    fill.data.shape = "RECTANGLE"
    fill.data.size = 1.2
    fill.data.size_y = 0.90
    fill.data.energy = float(sky_fill)
    fill.data.color = (0.76, 0.86, 1.0)
    fill_dir = mathutils.Vector((0.0, 0.0, 0.02)) - fill.location
    fill.rotation_euler = fill_dir.to_track_quat("-Z", "Y").to_euler()

    # Warm dim interior ambient (not pitch black, not milky bright)
    w = bpy.data.worlds.new("atelier_room")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.045, 0.046, 0.050, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # Recessed warm lime-plaster wall behind the table (+Y side, never blocking front/side sun!)
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, back_wall_y, 0.55))
    wall = bpy.context.active_object
    wall.name = "back_wall"
    wall.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    wall.data.materials.append(cb.make_lime_plaster_mat("atelier_wall", base_rgb=(0.45, 0.42, 0.37)))

    if with_window_shadow:
        sdir = sun_vec.normalized()
        ctr = mathutils.Vector((0.0, 0.0, 0.015)) + sdir * 0.90
        bm = bmesh.new()
        E = 2.0
        hw, hh = 0.25, 0.15

        def add_quad(x0, y0, x1, y1):
            vs = [bm.verts.new((x0, y0, 0)), bm.verts.new((x1, y0, 0)), bm.verts.new((x1, y1, 0)), bm.verts.new((x0, y1, 0))]
            bm.faces.new(vs)

        add_quad(-E, -E, E, -hh)
        add_quad(-E, hh, E, E)
        add_quad(-E, -hh, -hw, hh)
        add_quad(hw, -hh, E, hh)
        me = bpy.data.meshes.new("window_gobo")
        bm.to_mesh(me)
        bm.free()
        gobo = bpy.data.objects.new("window_gobo", me)
        sc.collection.objects.link(gobo)
        gobo.location = ctr
        gobo.rotation_euler = sdir.to_track_quat("Z", "Y").to_euler()
        gm, gN, _ = cb.new_mat("gobo_mat")
        gN["Principled BSDF"].inputs["Base Color"].default_value = (0.02, 0.02, 0.02, 1.0)
        gobo.data.materials.append(gm)
        gobo.visible_camera = False
        gobo.visible_glossy = False
        gobo.visible_transmission = False

    return sun


def render_L02():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.004, exposure=-0.10, look="AgX - Medium High Contrast")
    bot_img = cb.load_npy_float_image("cup_still_bot", os.path.join(MAPS_DIR, "cup_still_bot.npy"))
    wal_img = cb.load_npy_float_image("cup_still_wall", os.path.join(MAPS_DIR, "cup_still_wall.npy"))

    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.name = "oak_table"
    table.data.materials.append(cb.make_pale_oak_mat("oak_L02", grain_y=0.18, contrast=0.72))

    # sun azim=160, elev=26 puts the full blazing golden nephroid heart on the FAR (+Y) side of the bowl floor!
    build_bowl(tag="_s2", location=(0.0, 0.0, 0.0), bot_img=bot_img, wall_img=wal_img, caustic_gain=22.0, caustic_tint=(1.0, 0.85, 0.56))
    build_room_lighting(sun_elev=26.0, sun_azim=160.0, sun_energy=4.4, sun_color=(1.0, 0.82, 0.58), sky_fill=14.0, with_window_shadow=True)

    cb.setup_camera("cam_L02", pos=(0.038, -0.148, 0.175), target=(0.0, 0.004, 0.012), lens_mm=66.0, fstop=7.1, focus_target=(0.0, 0.005, 0.008))

    out_path = os.path.join(LOOKDEV_DIR, "L02_one_bowl.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L02] rendered in {time.time()-t0:.1f}s -> {out_path}")


def render_L03():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.004, exposure=-0.10, look="AgX - Medium High Contrast")
    bot_img = cb.load_npy_float_image("cup_rip_bot", os.path.join(MAPS_DIR, "cup_ripple_bot.npy"))
    wal_img = cb.load_npy_float_image("cup_rip_wall", os.path.join(MAPS_DIR, "cup_ripple_wall.npy"))

    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.name = "oak_table"
    table.data.materials.append(cb.make_pale_oak_mat("oak_L03", grain_y=0.18, contrast=0.65))

    build_bowl(
        tag="_s3",
        location=(0.0, 0.0, 0.0),
        bot_img=bot_img,
        wall_img=wal_img,
        caustic_gain=16.0,
        caustic_tint=(1.0, 0.86, 0.60),
        ripple_npy=os.path.join(MAPS_DIR, "cup_ripple_ripple_height.npy"),
    )
    build_room_lighting(sun_elev=26.0, sun_azim=160.0, sun_energy=4.4, sun_color=(1.0, 0.82, 0.58), sky_fill=14.0, with_window_shadow=True)

    cb.setup_camera("cam_L03", pos=(0.020, -0.105, 0.168), target=(0.0, 0.004, 0.010), lens_mm=70.0, fstop=9.0, focus_target=(0.0, 0.004, 0.008))

    out_path = os.path.join(LOOKDEV_DIR, "L03_ripple_swallowtail.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L03] rendered in {time.time()-t0:.1f}s -> {out_path}")


def render_L09():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.004, exposure=-0.05, look="AgX - Medium High Contrast")
    bot_img = cb.load_npy_float_image("cup_still_bot", os.path.join(MAPS_DIR, "cup_still_bot.npy"))
    wal_img = cb.load_npy_float_image("cup_still_wall", os.path.join(MAPS_DIR, "cup_still_wall.npy"))

    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.name = "oak_table"
    table.data.materials.append(cb.make_pale_oak_mat("oak_L09", grain_y=0.18, contrast=0.72))

    build_bowl(tag="_L", location=(-0.068, 0.0, 0.0), bot_img=bot_img, wall_img=wal_img, caustic_gain=24.0, caustic_tint=(1.0, 0.78, 0.46))
    build_bowl(tag="_R", location=(0.068, 0.0, 0.0), bot_img=bot_img, wall_img=wal_img, caustic_gain=24.0, caustic_tint=(1.0, 0.78, 0.46))

    build_room_lighting(sun_elev=26.0, sun_azim=160.0, sun_energy=4.2, sun_color=(1.0, 0.72, 0.42), sky_fill=12.0, with_window_shadow=True)

    # Wide oblique 3/4 view showing BOTH complete bowls & BOTH glowing hearts clearly, shadows meeting on oak
    cb.setup_camera("cam_L09", pos=(0.105, -0.278, 0.258), target=(0.0, 0.002, 0.012), lens_mm=58.0, fstop=7.1, focus_target=(0.0, 0.0, 0.010))

    out_path = os.path.join(LOOKDEV_DIR, "L09_two_bowls_meet.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L09] rendered in {time.time()-t0:.1f}s -> {out_path}")


def render_L10():
    t0 = time.time()
    sc = cb.init_cycles_optix(
        samples=640, threshold=0.004, exposure=-0.35, look="AgX - Medium High Contrast",
        caustics_reflective=False, caustics_refractive=False
    )
    bot_img = cb.load_npy_float_image("cup_still_bot", os.path.join(MAPS_DIR, "cup_still_bot.npy"))
    wal_img = cb.load_npy_float_image("cup_still_wall", os.path.join(MAPS_DIR, "cup_still_wall.npy"))
    drop_img = cb.load_npy_float_image("drop_caustic", os.path.join(MAPS_DIR, "drop_caustic.npy"))

    dx_, dy_ = 0.0, -0.045
    span = 0.026
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.name = "oak_table"
    # Macro-scale oak grain (6x finer, darker honey contrast, higher micro bump) for tactile 5mm wood fibres
    oak_mat = cb.make_pale_oak_mat(
        "oak_L10",
        grain_y=0.18,
        contrast=1.0,
        caustic_img=drop_img,
        uv_bounds=(dx_ - span, dx_ + span, dy_ - span, dy_ + span, "XY"),
        caustic_gain=3.4,
        caustic_tint=(1.0, 0.90, 0.72),
    )
    for node in oak_mat.node_tree.nodes:
        if node.type == "TEX_WAVE":
            node.inputs["Scale"].default_value *= 6.0
        elif node.type == "TEX_NOISE":
            node.inputs["Scale"].default_value *= 6.0
        elif node.type == "BUMP":
            node.inputs["Strength"].default_value = 0.25
    table.data.materials.append(oak_mat)

    build_bowl(tag="_10L", location=(-0.066, 0.068, 0.0), bot_img=bot_img, wall_img=wal_img, caustic_gain=18.0, caustic_tint=(1.0, 0.78, 0.48))
    build_bowl(tag="_10R", location=(0.066, 0.068, 0.0), bot_img=bot_img, wall_img=wal_img, caustic_gain=18.0, caustic_tint=(1.0, 0.78, 0.48))

    # Match drop_photons_v7(da=0.0052, theta=98.0)
    da_, dth_ = 0.0052, 98.0
    Rs = da_ / math.sin(math.radians(dth_))
    hcap = Rs * (1.0 - math.cos(math.radians(dth_)))
    prof = []
    nk = 64
    a0 = math.radians(dth_)
    for k in range(nk + 1):
        a = a0 * (1.0 - k / nk)
        prof.append((max(1e-7, Rs * math.sin(a)), Rs * math.cos(a) - (Rs - hcap) + 0.00002))
    prof = list(reversed(prof)) + [(1e-7, 0.00002)]
    drop = uv_lathe("water_drop", prof, steps=160)
    drop.location = (dx_, dy_, 0.0)
    drop.data.materials.append(make_liquid_mat("drop_water_mat", 1.333, tea_abs=(0.02, 0.01, 0.005)))

    build_room_lighting(sun_elev=18.0, sun_azim=-112.0, sun_energy=3.4, sun_color=(1.0, 0.82, 0.56), sky_fill=9.5, with_window_shadow=False, back_wall_y=0.75)

    # Deep macro f/22 so oak fibres + droplet + projected focal caustic jewel are all tack-sharp
    cb.setup_camera("cam_L10", pos=(-0.002, -0.098, 0.0135), target=(0.0050, -0.043, 0.0022), lens_mm=88.0, fstop=22.0, focus_target=(dx_ + 0.006, dy_, 0.0014))

    raw_out = os.path.join(LOOKDEV_DIR, "_L10_raw.png")
    sc.render.filepath = raw_out
    bpy.ops.render.render(write_still=True)
    print(f"[L10] raw rendered in {time.time()-t0:.1f}s -> {raw_out}")


if __name__ == "__main__":
    which = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1 else "all"
    if which in ("all", "L02"):
        render_L02()
    if which in ("all", "L03"):
        render_L03()
    if which in ("all", "L09"):
        render_L09()
    if which in ("all", "L10"):
        render_L10()
