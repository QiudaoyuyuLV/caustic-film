"""Render Look-dev stills L01 (Opening Fold) & L08 (Analytical Airy Deep Push) in Blender 4.5.9 OptiX + AgX."""
import os
import sys
import math
import time
import bpy
import mathutils

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
MAPS_DIR = os.path.join(ROOT_DIR, "maps")
LOOKDEV_DIR = os.path.join(ROOT_DIR, "lookdev")
sys.path.insert(0, SRC_DIR)

import common_blender as cb


def render_L01():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.004, exposure=0.0, look="AgX - Medium High Contrast")
    airy_img = cb.load_npy_float_image("airy_s1_fold", os.path.join(MAPS_DIR, "airy_s1_fold.npy"))

    # Honed dark architectural basalt plane (centered 3.6mm x 2.7mm map on larger 12mm x 9mm stone slab so zero edge cutoff)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
    slab = bpy.context.active_object
    slab.name = "basalt_micro_slab"
    slab.scale = (0.012, 0.009, 1.0)
    slab.data.materials.append(
        cb.make_dark_basalt_mat(
            "basalt_L01",
            base_rgb=(0.055, 0.058, 0.062),
            caustic_img=airy_img,
            caustic_gain=4.5,
            use_uv=False,
            uv_bounds=(-0.0018, 0.0018, -0.00135, 0.00135, "XY"),
        )
    )

    # Grazing architectural rim light catching micro mineral crystals on the dark basalt
    bpy.ops.object.light_add(type="AREA", location=(-0.006, 0.005, 0.0018))
    rim = bpy.context.active_object
    rim.data.shape = "RECTANGLE"
    rim.data.size = 0.005
    rim.data.size_y = 0.004
    rim.data.energy = 0.00055
    rim.data.color = (1.0, 0.86, 0.68)
    rim.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.0)) - rim.location).to_track_quat("-Z", "Y").to_euler()

    w = bpy.data.worlds.new("dark_room")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.005, 0.005, 0.006, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # Oblique crisp macro camera (kept strictly over the 3.6x2.7mm map zone)
    cb.setup_camera("cam_L01", pos=(0.00015, -0.0016, 0.0025), target=(0.0, 0.0, 0.0), lens_mm=58.0, fstop=None, clip_start=0.0002)

    out_path = os.path.join(LOOKDEV_DIR, "L01_opening_fold.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L01] rendered in {time.time()-t0:.1f}s -> {out_path}")


def render_L08():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.004, exposure=0.0, look="AgX - Medium High Contrast")
    airy8_img = cb.load_npy_float_image("airy_s8_push", os.path.join(MAPS_DIR, "airy_s8_push.npy"))

    # Fine hand-troweled dark-toned chapel lime plaster wall segment (12mm x 9mm slab with 3.6x2.7mm projection)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
    slab = bpy.context.active_object
    slab.name = "plaster_micro_push"
    slab.scale = (0.012, 0.009, 1.0)
    slab.data.materials.append(
        cb.make_lime_plaster_mat(
            "plaster_L08",
            base_rgb=(0.09, 0.095, 0.092),
            caustic_img=airy8_img,
            caustic_gain=4.0,
            use_uv=False,
            uv_bounds=(-0.0018, 0.0018, -0.00135, 0.00135, "XY"),
        )
    )

    bpy.ops.object.light_add(type="AREA", location=(0.006, 0.0045, 0.0020))
    rim = bpy.context.active_object
    rim.data.shape = "RECTANGLE"
    rim.data.size = 0.005
    rim.data.size_y = 0.004
    rim.data.energy = 0.00035
    rim.data.color = (0.80, 0.94, 0.88)
    rim.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.0)) - rim.location).to_track_quat("-Z", "Y").to_euler()

    w = bpy.data.worlds.new("dark_chapel_push")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.005, 0.006, 0.006, 1.0)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0

    cb.setup_camera("cam_L08", pos=(-0.00012, -0.0015, 0.0024), target=(0.0, 0.0, 0.0), lens_mm=58.0, fstop=None, clip_start=0.0002)

    out_path = os.path.join(LOOKDEV_DIR, "L08_airy_push.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L08] rendered in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    which = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1 else "all"
    if which in ("all", "L01"):
        render_L01()
    if which in ("all", "L08"):
        render_L08()
