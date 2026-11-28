"""Render Look-dev stills L04 (Water Courtyard), L05 (Snell's Window), L06 (Prismatic Birth) in Blender 4.5.9 OptiX + AgX."""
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

L_TILE = 4.0
DEPTH = 1.18
# Pool bounds (bounded sunlit architectural courtyard: 5.2 m wide x 9.6 m long, NOT an infinite Backrooms tunnel!)
PX0, PX1 = -1.6, 3.6
PY0, PY1 = -2.2, 7.4
SUN_VEC = mathutils.Vector((0.16, 0.44, 0.883)).normalized()


def build_water_surface_mesh(height_npy, x0=-1.6, x1=3.6, y0=-2.2, y1=7.4, nx=320, ny=520):
    """Build displaced 3D water surface mesh at z=0 with +Z upward normals."""
    hf = np.load(height_npy)
    ns = hf.shape[0]
    bm = bmesh.new()
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    verts = []
    for j in range(ny + 1):
        y = y0 + j * dy
        v = ((y % L_TILE) / L_TILE) * ns
        iv = int(v) % ns
        fv = v - int(v)
        iv2 = (iv + 1) % ns
        row = []
        for i in range(nx + 1):
            x = x0 + i * dx
            u = ((x % L_TILE) / L_TILE) * ns
            iu = int(u) % ns
            fu = u - int(u)
            iu2 = (iu + 1) % ns
            z = (
                (hf[iv, iu] * (1.0 - fu) + hf[iv, iu2] * fu) * (1.0 - fv)
                + (hf[iv2, iu] * (1.0 - fu) + hf[iv2, iu2] * fu) * fv
            )
            row.append(bm.verts.new((x, y, float(z))))
        verts.append(row)
    for j in range(ny):
        r0 = verts[j]
        r1 = verts[j + 1]
        for i in range(nx):
            f = bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i]))
            f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Ensure normals point +Z
    for f in bm.faces:
        if f.normal.z < 0:
            f.normal_flip()
    me = bpy.data.meshes.new("water_surface")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("water_surface", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def make_water_surface_mat(caustic_img=None):
    """Physically exact refractive surface for camera/glossy/transmission rays + wave-modulated shadow rays for volumetric sun shafts."""
    m, N, L = cb.new_mat("water_surface_mat")
    P = N["Principled BSDF"]
    P.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    P.inputs["Roughness"].default_value = 0.0
    P.inputs["Transmission Weight"].default_value = 1.0
    P.inputs["IOR"].default_value = 1.333

    lp = N.new("ShaderNodeLightPath")
    tr = N.new("ShaderNodeBsdfTransparent")
    if caustic_img is not None:
        # Modulate sun shadow transmission by the water caustic pattern so real 3D sunbeams appear underwater!
        geo = N.new("ShaderNodeNewGeometry")
        sep = N.new("ShaderNodeSeparateXYZ")
        L.new(geo.outputs["Position"], sep.inputs["Vector"])
        # Wrap tile coordinates modulo L_TILE=4.0
        mx = N.new("ShaderNodeMath"); mx.operation = "MULTIPLY"; mx.inputs[1].default_value = 1.0 / L_TILE
        my = N.new("ShaderNodeMath"); my.operation = "MULTIPLY"; my.inputs[1].default_value = 1.0 / L_TILE
        L.new(sep.outputs["X"], mx.inputs[0])
        L.new(sep.outputs["Y"], my.inputs[0])
        comb = N.new("ShaderNodeCombineXYZ")
        L.new(mx.outputs[0], comb.inputs["X"])
        L.new(my.outputs[0], comb.inputs["Y"])
        tex = N.new("ShaderNodeTexImage")
        tex.image = caustic_img
        tex.extension = "REPEAT"
        L.new(comb.outputs["Vector"], tex.inputs["Vector"])
        # Remap caustic intensity into [0.15, 1.0] transparent shadow filter
        mr = N.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.25
        mr.inputs["From Max"].default_value = 2.8
        mr.inputs["To Min"].default_value = 0.14
        mr.inputs["To Max"].default_value = 1.0
        L.new(tex.outputs["Color"], mr.inputs["Value"])
        comb_c = N.new("ShaderNodeCombineColor")
        L.new(mr.outputs["Result"], comb_c.inputs["Red"])
        L.new(mr.outputs["Result"], comb_c.inputs["Green"])
        L.new(mr.outputs["Result"], comb_c.inputs["Blue"])
        L.new(comb_c.outputs["Color"], tr.inputs["Color"])
    else:
        tr.inputs["Color"].default_value = (0.92, 0.96, 1.0, 1.0)

    mixs = N.new("ShaderNodeMixShader")
    L.new(lp.outputs["Is Shadow Ray"], mixs.inputs["Fac"])
    L.new(P.outputs["BSDF"], mixs.inputs[1])
    L.new(tr.outputs["BSDF"], mixs.inputs[2])
    L.new(mixs.outputs["Shader"], N["Material Output"].inputs["Surface"])
    return m


def make_pool_travertine_mat(name, caustic_img, caustic_gain=4.5, is_wall=False, lane_x=None, tile_size=0.38):
    """Tiled travertine floor/wall with triplanar 4m caustic projection (zero smeared streaks on side walls or step risers)."""
    m = cb.make_travertine_mat(
        name=name,
        tile_size=tile_size,
        grout_w=0.005,
        caustic_img=None,
        is_wall=is_wall,
        lane_x=lane_x,
    )
    N = m.node_tree.nodes
    L = m.node_tree.links
    P = N["Principled BSDF"]
    P.inputs["Roughness"].default_value = 0.62
    if "Specular IOR Level" in P.inputs:
        P.inputs["Specular IOR Level"].default_value = 0.28
    if caustic_img is None:
        return m

    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs["Vector"])
    nsep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Normal"], nsep.inputs["Vector"])
    ax = N.new("ShaderNodeMath"); ax.operation = "ABSOLUTE"; L.new(nsep.outputs["X"], ax.inputs[0])
    az = N.new("ShaderNodeMath"); az.operation = "ABSOLUTE"; L.new(nsep.outputs["Z"], az.inputs[0])
    # Horizontal top face (abs(Nz) > 0.5) -> (X, Y)
    isz = N.new("ShaderNodeMath"); isz.operation = "GREATER_THAN"; isz.inputs[1].default_value = 0.5
    L.new(az.outputs[0], isz.inputs[0])
    # Side wall face (abs(Nx) > 0.5) -> (Y, Z), else (X, Z)
    isx = N.new("ShaderNodeMath"); isx.operation = "GREATER_THAN"; isx.inputs[1].default_value = 0.5
    L.new(ax.outputs[0], isx.inputs[0])

    # U = mix(X, Y, isx) ; V = mix(Z, Y, isz)
    mixu = N.new("ShaderNodeMix"); mixu.data_type = "FLOAT"
    L.new(isx.outputs[0], mixu.inputs["Factor"]); L.new(sep.outputs["X"], mixu.inputs[2]); L.new(sep.outputs["Y"], mixu.inputs[3])
    mixv = N.new("ShaderNodeMix"); mixv.data_type = "FLOAT"
    L.new(isz.outputs[0], mixv.inputs["Factor"]); L.new(sep.outputs["Z"], mixv.inputs[2]); L.new(sep.outputs["Y"], mixv.inputs[3])

    mx = N.new("ShaderNodeMath"); mx.operation = "MULTIPLY"; mx.inputs[1].default_value = 1.0 / L_TILE
    my = N.new("ShaderNodeMath"); my.operation = "MULTIPLY"; my.inputs[1].default_value = 1.0 / L_TILE
    L.new(mixu.outputs[0], mx.inputs[0])
    L.new(mixv.outputs[0], my.inputs[0])
    comb = N.new("ShaderNodeCombineXYZ")
    L.new(mx.outputs[0], comb.inputs["X"])
    L.new(my.outputs[0], comb.inputs["Y"])

    tex = N.new("ShaderNodeTexImage")
    tex.image = caustic_img
    tex.extension = "REPEAT"
    tex.interpolation = "Cubic"
    L.new(comb.outputs["Vector"], tex.inputs["Vector"])

    # Multiply caustic irradiance by base color socket
    base_socket = P.inputs["Base Color"].links[0].from_socket
    mul = N.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs["Factor"].default_value = 1.0
    L.new(base_socket, mul.inputs[6])
    L.new(tex.outputs["Color"], mul.inputs[7])
    L.new(mul.outputs[2], P.inputs["Emission Color"])
    P.inputs["Emission Strength"].default_value = float(caustic_gain) / math.pi
    return m


def add_water_volume(clear_turquoise=True):
    """Clear Mediterranean turquoise water volume strictly below the wave troughs (z in [-1.18, -0.04])."""
    sc = bpy.context.scene
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.5 * (PX0 + PX1), 0.5 * (PY0 + PY1), -0.61))
    ob = bpy.context.active_object
    ob.name = "water_volume"
    ob.scale = ((PX1 - PX0) - 0.02, (PY1 - PY0) - 0.02, 1.14)
    m, N, L = cb.new_mat("water_vol_mat")
    N.remove(N["Principled BSDF"])
    va = N.new("ShaderNodeVolumeAbsorption")
    vs = N.new("ShaderNodeVolumeScatter")
    addv = N.new("ShaderNodeAddShader")
    if clear_turquoise:
        # Sunlit crystalline Riviera aquamarine attenuation + delicate Tyndall haze
        va.inputs["Color"].default_value = (0.38, 0.88, 0.95, 1.0)
        va.inputs["Density"].default_value = 0.28
        vs.inputs["Color"].default_value = (0.28, 0.78, 0.90, 1.0)
        vs.inputs["Density"].default_value = 0.022
    else:
        # Ultra-clear mineral spring cyan-white for L06 prismatic spectral clarity
        va.inputs["Color"].default_value = (0.68, 0.90, 0.95, 1.0)
        va.inputs["Density"].default_value = 0.14
        vs.inputs["Color"].default_value = (0.48, 0.78, 0.90, 1.0)
        vs.inputs["Density"].default_value = 0.012
    vs.inputs["Anisotropy"].default_value = 0.76
    L.new(va.outputs["Volume"], addv.inputs[0])
    L.new(vs.outputs["Volume"], addv.inputs[1])
    L.new(addv.outputs["Shader"], N["Material Output"].inputs["Volume"])
    ob.data.materials.append(m)
    return ob


def build_courtyard_architecture(caustic_img, caustic_gain=4.8, clear_turquoise=True, lane_x=1.40):
    sc = bpy.context.scene

    # 1. Travertine pool floor (light-linked OFF direct sun so caustics aren't double-counted, OR low direct sun)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.5 * (PX0 + PX1), 0.5 * (PY0 + PY1), -DEPTH))
    floor = bpy.context.active_object
    floor.name = "pool_floor"
    floor.scale = (PX1 - PX0, PY1 - PY0, 1.0)
    floor.data.materials.append(make_pool_travertine_mat("floor_trav", caustic_img, caustic_gain=caustic_gain, is_wall=False, lane_x=lane_x))

    # 2. Bounded travertine side walls + far stepped courtyard wall + back wall (NO infinite tunnel!)
    wall_mat = make_pool_travertine_mat("wall_trav", caustic_img, caustic_gain=caustic_gain * 0.45, is_wall=True)
    parapet_mat = cb.make_travertine_mat("parapet_trav", tile_size=0.60, grout_w=0.004)

    def add_wall(name, loc, scale):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        w = bpy.context.active_object
        w.name = name
        w.scale = scale
        w.data.materials.append(wall_mat)
        return w

    # Left & right walls (x = PX0 and x = PX1), extending slightly above water (z up to +0.55) for sunlit architectural parapet
    cx = 0.5 * (PX0 + PX1)
    cy = 0.5 * (PY0 + PY1)
    lw = PX1 - PX0
    ll = PY1 - PY0
    add_wall("wall_left", (PX0 - 0.15, cy, -0.35), (0.30, ll + 0.6, 1.75))
    add_wall("wall_right", (PX1 + 0.15, cy, -0.35), (0.30, ll + 0.6, 1.75))
    add_wall("wall_back", (cx, PY0 - 0.15, -0.35), (lw + 0.6, 0.30, 1.75))
    # Far sunlit architectural end wall & submerged travertine steps (at y = PY1 = 7.4)
    add_wall("wall_far", (cx, PY1 + 0.15, -0.25), (lw + 0.6, 0.30, 1.95))

    # Submerged sunlit steps at far end (y in [5.8, 7.4]) giving unmistakable architectural scale
    for si in range(4):
        step_z = -DEPTH + 0.22 * (si + 0.5)
        step_y = PY1 - 0.38 * (3 - si) - 0.19
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, step_y, step_z))
        st = bpy.context.active_object
        st.name = f"courtyard_step_{si}"
        st.scale = (lw, 0.38, 0.22 * (si + 1))
        st.location.z = -DEPTH + 0.11 * (si + 1)
        st.data.materials.append(make_pool_travertine_mat(f"step_mat_{si}", caustic_img, caustic_gain=caustic_gain * 0.7, is_wall=False))

    # Sunlit cantilevered travertine coping & colonnade beam overhead at far end (gives Snell's window architectural framing!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(PX0 - 0.20, cy, 0.55))
    copL = bpy.context.active_object
    copL.scale = (0.45, ll + 0.6, 0.16)
    copL.data.materials.append(parapet_mat)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(PX1 + 0.20, cy, 0.55))
    copR = bpy.context.active_object
    copR.scale = (0.45, ll + 0.6, 0.16)
    copR.data.materials.append(parapet_mat)

    # Displaced 3D water surface mesh
    wsurf = build_water_surface_mesh(os.path.join(MAPS_DIR, "water_height.npy"), x0=PX0, x1=PX1, y0=PY0, y1=PY1)
    wsurf.data.materials.append(make_water_surface_mat(caustic_img=caustic_img))

    # Clear turquoise water volume box
    add_water_volume(clear_turquoise=clear_turquoise)

    # Physical Nishita Sky + soft procedural cloud wisps overhead (visible inside Snell's window!)
    sc = bpy.context.scene
    w = bpy.data.worlds.new("courtyard_sky")
    sc.world = w
    w.use_nodes = True
    wN = w.node_tree.nodes
    wL = w.node_tree.links
    bg = wN["Background"]

    sky = wN.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(1.2)
    sky.sun_intensity = 1.2
    sky.sun_elevation = math.asin(SUN_VEC.z)
    sky.sun_rotation = math.atan2(SUN_VEC.x, SUN_VEC.y)
    sky.altitude = 120.0
    sky.air_density = 1.0
    sky.dust_density = 0.6
    sky.ozone_density = 1.4

    # Fair-weather cumulus clouds modulated on upper hemisphere
    tc = wN.new("ShaderNodeTexCoord")
    sep = wN.new("ShaderNodeSeparateXYZ")
    wL.new(tc.outputs["Generated"], sep.inputs["Vector"])
    divx = wN.new("ShaderNodeMath"); divx.operation = "DIVIDE"
    divy = wN.new("ShaderNodeMath"); divy.operation = "DIVIDE"
    maxz = wN.new("ShaderNodeMath"); maxz.operation = "MAXIMUM"; maxz.inputs[1].default_value = 0.12
    wL.new(sep.outputs["Z"], maxz.inputs[0])
    wL.new(sep.outputs["X"], divx.inputs[0]); wL.new(maxz.outputs[0], divx.inputs[1])
    wL.new(sep.outputs["Y"], divy.inputs[0]); wL.new(maxz.outputs[0], divy.inputs[1])
    cvec = wN.new("ShaderNodeCombineXYZ")
    wL.new(divx.outputs[0], cvec.inputs["X"]); wL.new(divy.outputs[0], cvec.inputs["Y"])

    cnoise = wN.new("ShaderNodeTexNoise")
    cnoise.inputs["Scale"].default_value = 0.65
    cnoise.inputs["Detail"].default_value = 6.0
    cnoise.inputs["Roughness"].default_value = 0.58
    cnoise.inputs["Distortion"].default_value = 0.35
    wL.new(cvec.outputs["Vector"], cnoise.inputs["Vector"])

    cramp = wN.new("ShaderNodeMapRange")
    cramp.inputs["From Min"].default_value = 0.48
    cramp.inputs["From Max"].default_value = 0.72
    cramp.inputs["To Min"].default_value = 0.0
    cramp.inputs["To Max"].default_value = 0.85
    wL.new(cnoise.outputs["Fac"], cramp.inputs["Value"])

    cmix = wN.new("ShaderNodeMix"); cmix.data_type = "RGBA"
    wL.new(cramp.outputs["Result"], cmix.inputs["Factor"])
    wL.new(sky.outputs["Color"], cmix.inputs[6])
    cmix.inputs[7].default_value = (1.25, 1.42, 1.70, 1.0)
    wL.new(cmix.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.055

    # Real Cycles Sun for crisp wall/step lighting & underwater Tyndall shafts
    bpy.ops.object.light_add(type="SUN", location=(0.0, 0.0, 4.0))
    sun = bpy.context.active_object
    sun.name = "courtyard_sun"
    sun.data.energy = 2.2
    sun.data.angle = math.radians(0.55)
    sun.data.color = (1.0, 0.94, 0.84)
    sun.rotation_euler = (-SUN_VEC).to_track_quat("-Z", "Y").to_euler()

    # Light-link: exclude pool_floor from direct sun so floor uses ONLY physical photon caustic map (no double-counting!)
    try:
        coll = bpy.data.collections.new("sun_no_floor")
        for ob in sc.objects:
            if ob != floor:
                coll.objects.link(ob)
        sun.light_linking.receiver_collection = coll
    except Exception as ex:
        print("[courtyard] light linking note:", ex)


def render_L04():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.005, exposure=-0.75, look="AgX - Medium High Contrast")
    c_img = cb.load_npy_float_image("court_mono", os.path.join(MAPS_DIR, "court_caustic_mono.npy"))
    build_courtyard_architecture(c_img, caustic_gain=1.65, clear_turquoise=True, lane_x=1.55)

    # Diagonal underwater composition looking across sunlit travertine floor toward submerged far steps
    cb.setup_camera("cam_L04", pos=(0.15, 0.10, -0.78), target=(1.45, 4.60, -0.82), lens_mm=34.0, fstop=None)

    out_path = os.path.join(LOOKDEV_DIR, "L04_water_courtyard.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L04] rendered in {time.time()-t0:.1f}s -> {out_path}")


def render_L05():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.005, exposure=-0.70, look="AgX - Medium High Contrast")
    c_img = cb.load_npy_float_image("court_mono", os.path.join(MAPS_DIR, "court_caustic_mono.npy"))
    build_courtyard_architecture(c_img, caustic_gain=1.55, clear_turquoise=True, lane_x=1.55)

    # Upward-tilted underwater camera looking into brilliant azure 97-deg Snell's Window + sunlit courtyard parapet edge
    cb.setup_camera("cam_L05", pos=(0.75, 0.55, -0.98), target=(1.45, 2.35, 0.25), lens_mm=24.0, fstop=None)

    out_path = os.path.join(LOOKDEV_DIR, "L05_snells_window.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L05] rendered in {time.time()-t0:.1f}s -> {out_path}")


def render_L06():
    t0 = time.time()
    sc = cb.init_cycles_optix(samples=512, threshold=0.005, exposure=-0.70, look="AgX - Medium High Contrast")
    d_img = cb.load_npy_float_image("court_disp", os.path.join(MAPS_DIR, "court_caustic_disp.npy"))
    build_courtyard_architecture(d_img, caustic_gain=2.05, clear_turquoise=False, lane_x=1.55)

    # Dynamic sweeping low-angle oblique view across pale limestone floor showing continuous diamond prismatic fire
    cb.setup_camera("cam_L06", pos=(0.30, 0.65, -0.96), target=(1.65, 4.30, -1.04), lens_mm=38.0, fstop=None)

    out_path = os.path.join(LOOKDEV_DIR, "L06_prismatic_birth.png")
    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[L06] rendered in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    which = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1 else "all"
    if which in ("all", "L04"):
        render_L04()
    if which in ("all", "L05"):
        render_L05()
    if which in ("all", "L06"):
        render_L06()
