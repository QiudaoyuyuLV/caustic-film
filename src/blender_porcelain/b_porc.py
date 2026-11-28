# v6 PORCELAIN version (shots 2, 3, 9, 10): glossy white porcelain cup(s) with water/tea on oak.
# Interior light (direct + glaze-reflected nephroid caustic + refraction through the liquid) comes from cup_photons.py maps,
# emitted from the inner surfaces (sun light-linked OFF them); Cycles does the sun on the outside, shadows, glaze, SSS, GI.
# Caustic light (light that passed through the glass) comes from our own photon map (glass_photons.py),
# added to the table as exitant radiance albedo*E/pi; Cycles does direct sun + glass shadow + glass appearance.
import bpy, bmesh, math, sys, os
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
import json
JOB = json.load(open(argv[0]))   # {'scene': {...}, 'frames': [{...}, ...]}
SCN = JOB['scene']
MODE = 'final'
WD = os.path.dirname(os.path.abspath(__file__))
SPP = int(SCN.get('spp', 512))
R_OUT = 0.036; R_IN = 0.0335; B = 0.009; HGT = 0.105; WL = 0.072
ELEV = float(SCN.get('elev', 16.0)); SUN_STRENGTH = float(SCN.get('sun_strength', 6.0))
MAP = os.path.join(WD, SCN.get('map', 'glass_caustic_E.png')); MAP_SCALE = 32.0
X0, X1, Y0, Y1 = SCN.get('extent', [-0.16, 0.16, -0.46, 0.06])

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'; prefs.get_devices()
for d in prefs.devices:
    d.use = (d.type == 'OPTIX')
sc.cycles.device = 'GPU'
sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
sc.cycles.max_bounces = 24; sc.cycles.transmission_bounces = 24; sc.cycles.glossy_bounces = 12
sc.cycles.transparent_max_bounces = 16
sc.cycles.samples = SPP; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.004
sc.cycles.use_denoising = True; sc.cycles.denoiser = 'OPTIX'
sc.cycles.blur_glossy = 0.0
sc.view_settings.view_transform = 'Standard'
sc.render.image_settings.file_format = 'OPEN_EXR'; sc.render.image_settings.color_depth = '32'
sc.render.film_transparent = False

def mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links

def lathe(name, prof, steps=192, mats=None):
    bm = bmesh.new()
    rings = []
    for (r, z) in prof:
        ring = []
        for k in range(steps):
            a = 2 * math.pi * k / steps
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)) if r > 1e-9 else None)
        if r <= 1e-9:
            c = bm.verts.new((0, 0, z)); ring = [c] * steps
        rings.append(ring)
    for i in range(len(rings) - 1):
        A, Bv = rings[i], rings[i + 1]
        for k in range(steps):
            k2 = (k + 1) % steps
            vs = [A[k], A[k2], Bv[k2], Bv[k]]
            uniq = []
            for v in vs:
                if v not in uniq:
                    uniq.append(v)
            if len(uniq) >= 3:
                f = bm.faces.new(uniq)
                f.smooth = True
                if mats:
                    f.material_index = mats[i]
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    return ob

# ---------------- table (oak, varnished) + caustic emission
bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0, 0, 0))
table = bpy.context.active_object; table.name = 'table'
m, N, L = mat('oak'); table.data.materials.append(m)
P = N['Principled BSDF']
geo = N.new('ShaderNodeNewGeometry')
sepw = N.new('ShaderNodeSeparateXYZ'); L.new(geo.outputs['Position'], sepw.inputs['Vector'])
# growth-ring bands: along y (grain runs toward the camera), wavy via low-freq noise
cw = N.new('ShaderNodeCombineXYZ')
mx = N.new('ShaderNodeMath'); mx.operation = 'MULTIPLY'; mx.inputs[1].default_value = 1.0
L.new(sepw.outputs['X'], mx.inputs[0]); L.new(mx.outputs[0], cw.inputs['X'])
my = N.new('ShaderNodeMath'); my.operation = 'MULTIPLY'; my.inputs[1].default_value = float(SCN.get('grain_y', 0.22))
L.new(sepw.outputs['Y'], my.inputs[0]); L.new(my.outputs[0], cw.inputs['Y'])
wave = N.new('ShaderNodeTexWave'); wave.wave_type = 'BANDS'; wave.bands_direction = 'X'
wave.inputs['Scale'].default_value = 15.0; wave.inputs['Distortion'].default_value = 11.0; wave.inputs['Detail'].default_value = 4
wave.inputs['Detail Scale'].default_value = 2.2; wave.inputs['Detail Roughness'].default_value = 0.7
L.new(cw.outputs['Vector'], wave.inputs['Vector'])
# fine fibres: noise stretched along y
cf = N.new('ShaderNodeCombineXYZ')
fx = N.new('ShaderNodeMath'); fx.operation = 'MULTIPLY'; fx.inputs[1].default_value = 900.0
fy = N.new('ShaderNodeMath'); fy.operation = 'MULTIPLY'; fy.inputs[1].default_value = 55.0
L.new(sepw.outputs['X'], fx.inputs[0]); L.new(sepw.outputs['Y'], fy.inputs[0])
L.new(fx.outputs[0], cf.inputs['X']); L.new(fy.outputs[0], cf.inputs['Y'])
noi = N.new('ShaderNodeTexNoise'); noi.inputs['Scale'].default_value = 1.0; noi.inputs['Detail'].default_value = 8; noi.inputs['Roughness'].default_value = 0.55
L.new(cf.outputs['Vector'], noi.inputs['Vector'])
# pores (oak rays/pores): sparse dark flecks
cp_ = N.new('ShaderNodeCombineXYZ')
px_ = N.new('ShaderNodeMath'); px_.operation = 'MULTIPLY'; px_.inputs[1].default_value = 2400.0
py_ = N.new('ShaderNodeMath'); py_.operation = 'MULTIPLY'; py_.inputs[1].default_value = 260.0
L.new(sepw.outputs['X'], px_.inputs[0]); L.new(sepw.outputs['Y'], py_.inputs[0])
L.new(px_.outputs[0], cp_.inputs['X']); L.new(py_.outputs[0], cp_.inputs['Y'])
por = N.new('ShaderNodeTexNoise'); por.inputs['Scale'].default_value = 1.0; por.inputs['Detail'].default_value = 2
L.new(cp_.outputs['Vector'], por.inputs['Vector'])
prm = N.new('ShaderNodeMapRange'); prm.inputs['From Min'].default_value = 0.60; prm.inputs['From Max'].default_value = 0.68
prm.inputs['To Min'].default_value = 0.0; prm.inputs['To Max'].default_value = 1.0
L.new(por.outputs['Fac'], prm.inputs['Value'])
mix = N.new('ShaderNodeMix'); mix.data_type = 'FLOAT'; mix.inputs['Factor'].default_value = 0.45
L.new(wave.outputs['Fac'], mix.inputs[2]); L.new(noi.outputs['Fac'], mix.inputs[3])
ramp = N.new('ShaderNodeValToRGB')
cr = ramp.color_ramp
WC = float(SCN.get('wood_contrast', 1.0))   # 1 = approved B look; <1 = calmer grain (heart framing)
def _wc(c, mid=(0.20, 0.095, 0.038)):
    return tuple(m + (x - m) * WC for x, m in zip(c, mid)) + (1,)
cr.elements[0].position = 0.20; cr.elements[0].color = _wc((0.055, 0.022, 0.009))
cr.elements[1].position = 0.85; cr.elements[1].color = _wc((0.50, 0.27, 0.11))
e = cr.elements.new(0.50); e.color = _wc((0.22, 0.10, 0.04))
L.new(mix.outputs[0], ramp.inputs['Fac'])
darken = N.new('ShaderNodeMix'); darken.data_type = 'RGBA'; darken.blend_type = 'MULTIPLY'
L.new(prm.outputs['Result'], darken.inputs[0]); L.new(ramp.outputs['Color'], darken.inputs[6]); darken.inputs[7].default_value = (0.35, 0.3, 0.28, 1)
ramp_out = darken.outputs[2]
P.inputs['Roughness'].default_value = 0.55
P.inputs['Coat Weight'].default_value = 0.35; P.inputs['Coat Roughness'].default_value = 0.2; P.inputs['Coat IOR'].default_value = 1.5
bump = N.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = 0.15; bump.inputs['Distance'].default_value = 0.0003
L.new(noi.outputs['Fac'], bump.inputs['Height']); L.new(bump.outputs['Normal'], P.inputs['Normal'])
L.new(ramp_out, P.inputs['Base Color'])


sunc = tuple(SCN.get('sunc', (1.0, 0.80, 0.58)))
K_EMIT = 1 / math.pi
MAPS = float(SCN.get('maps', 16.0))
# ---------------- porcelain cup geometry (must match cup_photons.py)
ZB = 0.007; ZR = float(SCN.get("cup_zr", 0.074)); A = float(SCN.get("cup_a", 0.036)); BS = float(SCN.get("cup_bs", 0.02)); TH = 0.0032
def rin(z): return A + BS * (z - ZB)
RRIM = rin(ZR)

def uv_lathe(name, prof, steps=256, uvf=None, close_center=False, mats=None):
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new('UVMap')
    rings = []
    for (r, z) in prof:
        rings.append([bm.verts.new((r * math.cos(2 * math.pi * k / steps - math.pi), r * math.sin(2 * math.pi * k / steps - math.pi), z)) for k in range(steps + 1)])
    for i in range(len(rings) - 1):
        for k in range(steps):
            vs = [rings[i + 1][k], rings[i + 1][k + 1], rings[i][k + 1], rings[i][k]]   # winding -> normals face 'left' of the profile
            f = bm.faces.new(vs); f.smooth = True
            mi = mats[i] if mats else 0
            f.material_index = mi
            if mats and mi == 0:
                f.smooth = False      # flat inner bottom: no crease shading at the wall corner
            if uvf:
                for lp, kk in zip(f.loops, (k, k + 1, k + 1, k)):
                    lp[uvl].uv = uvf(lp.vert.co, mi, kk / steps)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    return ob

def wall_uv(co):
    ang = math.atan2(co.y, co.x)
    if ang > math.pi - 1e-4:     # seam: k=0 and k=steps both sit at -pi/+pi; keep u continuous across the strip
        ang = -math.pi
    return ((ang + math.pi) / (2 * math.pi), (co.z - ZB) / (ZR - ZB))

def make_cup(tag):
    """ONE closed porcelain solid per cup (so random-walk SSS is physical): inner bottom (mat 0, planar UV = bottom map),
    inner wall (mat 1, UV = wall map), rim lip + outer wall + heel + foot ring + underside (mat 2)."""
    objs = {}
    prof = []; mats = []
    nr = 48
    for j in range(nr + 1):
        prof.append((max(1e-6, A * j / nr), ZB))
    nz = 64
    for i in range(1, nz + 1):
        z = ZB + (ZR - ZB) * i / nz; prof.append((rin(z), z))
    rr = TH / 2
    for k in range(1, 13):
        a = math.pi * k / 12
        prof.append((RRIM + rr - rr * math.cos(a), ZR + rr * 0.6 * math.sin(a)))
    for i in range(1, 22):
        z = ZR - 0.003 * i
        if z > 0.012:
            prof.append((rin(z) + TH, z))
    R12 = rin(0.012) + TH
    for k in range(0, 9):
        a = math.pi / 2 * k / 8
        prof.append((R12 - 0.006 * (1 - math.cos(a)), 0.012 - 0.006 * math.sin(a)))
    prof += [(R12 - 0.0065, 0.0045), (R12 - 0.0068, 0.0004), (R12 - 0.0075, 0.0), (R12 - 0.0095, 0.0), (R12 - 0.0100, 0.0025), (1e-6, 0.0030)]
    for i in range(len(prof) - 1):
        mats.append(0 if i < nr else (1 if i < nr + nz else 2))
    def uvf(co, mi, kf):
        if mi == 0:
            return ((co.x + A) / (2 * A), (co.y + A) / (2 * A))
        if mi == 1:
            return (kf, (co.z - ZB) / (ZR - ZB))
        return (0.0, 0.0)
    objs['body'] = uv_lathe('cup' + tag, prof, steps=256, uvf=uvf, mats=mats)
    objs['wall'] = objs['body']; objs['bottom'] = objs['body']
    # liquid: top surface (rings for ripple displacement) + side/bottom skin just inside the porcelain
    NR = 72
    lprof = [(max(1e-6, rin(ZW) * 0.999 * i / NR), ZW) for i in range(NR + 1)] + [(rin(ZB) * 0.999, ZB + 0.00005), (1e-6, ZB + 0.00005)]
    objs['ltop'] = uv_lathe('liquid' + tag, lprof, steps=256, mats=[0] * NR + [1, 1])
    objs['lside'] = None
    return objs

ZW = float(SCN.get('zw', 0.022))
porc_alb = tuple(SCN.get('porc', (0.86, 0.85, 0.82)))

def porcelain_mat(name, mapfile=None):
    m, N, L = mat(name); P = N['Principled BSDF']
    P.inputs['Base Color'].default_value = (*porc_alb, 1)
    P.inputs['Subsurface Weight'].default_value = float(SCN.get('sss', 0.35))
    P.inputs['Subsurface Radius'].default_value = (1.0, 0.75, 0.55)
    P.inputs['Subsurface Scale'].default_value = float(SCN.get('sss_scale', 0.0003))   # 1.5 mm leaked sun through the 3 mm wall (whole cup glowed)
    P.inputs['Roughness'].default_value = 0.45
    P.inputs['Coat Weight'].default_value = 1.0; P.inputs['Coat Roughness'].default_value = float(SCN.get('glaze_rough', 0.025)); P.inputs['Coat IOR'].default_value = 1.50
    img = None
    if mapfile:
        tc = N.new('ShaderNodeTexCoord')
        img = N.new('ShaderNodeTexImage'); img.extension = 'CLIP'; img.interpolation = 'Cubic'
        img.image = bpy.data.images.load(os.path.join(WD, mapfile)); img.image.colorspace_settings.name = 'Non-Color'
        L.new(tc.outputs['UV'], img.inputs['Vector'])
        mx = N.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs['Factor'].default_value = 1.0
        mx.inputs[6].default_value = (porc_alb[0] * sunc[0], porc_alb[1] * sunc[1], porc_alb[2] * sunc[2], 1)
        L.new(img.outputs['Color'], mx.inputs[7]); L.new(mx.outputs[2], P.inputs['Emission Color'])
        P.inputs['Emission Strength'].default_value = SUN_STRENGTH * MAPS * K_EMIT
    return m, P, img

TEA = tuple(SCN.get('tea', (3.0, 9.0, 25.0)))
def liquid_mat(name, ior):
    m, N, L = mat(name); P = N['Principled BSDF']
    P.inputs['Transmission Weight'].default_value = 1.0; P.inputs['IOR'].default_value = ior; P.inputs['Roughness'].default_value = 0.0
    ab = N.new('ShaderNodeVolumeAbsorption')
    # density d, colour c: sigma_a = d * (1 - c)  -> choose d = max(TEA), c = 1 - TEA/d
    d = max(TEA) + 1e-6
    ab.inputs['Color'].default_value = (1 - TEA[0] / d, 1 - TEA[1] / d, 1 - TEA[2] / d, 1); ab.inputs['Density'].default_value = d
    L.new(ab.outputs[0], N['Material Output'].inputs['Volume'])
    return m

cups = []
for ci in range(2 if SCN.get('cup2') else 1):
    tag = '' if ci == 0 else '_2'
    o = make_cup(tag)
    mw, Pw, imw = porcelain_mat('inner_wall_m' + tag, SCN.get('wallmap', 'porc_wall.png'))
    mb, Pb, imb = porcelain_mat('inner_bot_m' + tag, SCN.get('botmap', 'porc_bot.png'))
    mo, Po, _ = porcelain_mat('body_m' + tag, None)
    o['body'].data.materials.append(mb); o['body'].data.materials.append(mw); o['body'].data.materials.append(mo)
    o['ltop'].data.materials.append(liquid_mat('liq_air' + tag, 1.333)); o['ltop'].data.materials.append(liquid_mat('liq_por' + tag, 1.333 / 1.50))
    o['imgs'] = (imw, imb); o['P'] = (Pw, Pb)
    o['ltop_rest'] = [v.co.copy() for v in o['ltop'].data.vertices]
    cups.append(o)

# ---------------- shot 10: a sessile water drop on the oak (spherical cap), the film's first direct view of water
if SCN.get('drop'):
    dx_, dy_, da_, dth_ = SCN['drop']            # centre x, y, contact radius (m), contact angle (deg)
    Rs = da_ / math.sin(math.radians(dth_)); hcap = Rs * (1 - math.cos(math.radians(dth_)))
    prof = []
    nk = 40
    a0 = math.asin(min(1.0, da_ / Rs))
    for k in range(nk + 1):
        a = a0 * (1 - k / nk)
        prof.append((max(1e-7, Rs * math.sin(a)), Rs * math.cos(a) - (Rs - hcap) + 0.00002))
    prof = [(da_, 0.00002)] + prof[1:] if False else prof
    prof = list(reversed(prof))                  # from apex outward/down so the lathe normals face out
    prof = prof + [(1e-7, 0.00002)]
    dob = uv_lathe('drop', prof, steps=128)
    dob.location = (dx_, dy_, 0.0)
    m, N, L = mat('drop_water'); P = N['Principled BSDF']
    P.inputs['Transmission Weight'].default_value = 1.0; P.inputs['IOR'].default_value = 1.333; P.inputs['Roughness'].default_value = 0.0
    dob.data.materials.append(m)
    # the drop's own refracted sun focus on the oak: Cycles MNEE shadow caustics (drop = caster, table = receiver, sun = caustic light)
    try:
        dob.is_caustics_caster = True; table.is_caustics_receiver = True; _DROP_MNEE = True
    except Exception as ex:
        print('MNEE flags failed', ex); _DROP_MNEE = False

# ---------------- light: sun + the window it comes through (out of focus), dim room
bpy.ops.object.light_add(type='SUN', location=(0, 2, 2))
sun = bpy.context.active_object; sun.data.energy = SUN_STRENGTH; sun.data.angle = math.radians(0.53)
sun.data.color = sunc
if SCN.get('drop'):
    try:
        sun.data.cycles.is_caustics_light = True
    except Exception as ex:
        print('MNEE light flag failed', ex)
sun.rotation_euler = (math.radians(90 - ELEV) * -1, 0, math.radians(float(SCN.get('azim', 0.0))))    # points toward -y, down by ELEV
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.15, 3.0, 0.75))
win = bpy.context.active_object; win.scale = (1.4, 1.0, 1.1); win.rotation_euler = (math.radians(90), 0, 0)
mwn, N5, L5 = mat('window'); N5.remove(N5['Principled BSDF'])
em = N5.new('ShaderNodeEmission'); em.inputs['Strength'].default_value = float(SCN.get('win', 1.2)); em.inputs['Color'].default_value = (1.0, 0.86, 0.68, 1)
L5.new(em.outputs[0], N5['Material Output'].inputs['Surface']); win.data.materials.append(mwn)
win.visible_shadow = False
w = bpy.data.worlds.new('room'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs['Color'].default_value = tuple(SCN.get('room', (0.020, 0.016, 0.013))) + (1,)
w.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0

card_s = float(SCN.get('card', 0.0))
if card_s > 0:
    bpy.ops.mesh.primitive_plane_add(size=0.12, location=(-0.16, -0.10, 0.10))
    card = bpy.context.active_object; card.rotation_euler = (math.radians(90), 0, math.radians(-60))
    mc, Nc, Lc = mat('card'); Nc.remove(Nc['Principled BSDF']); ec = Nc.new('ShaderNodeEmission'); ec.inputs['Strength'].default_value = card_s
    ec.inputs['Color'].default_value = (1.0, 0.9, 0.78, 1); Lc.new(ec.outputs[0], Nc['Material Output'].inputs['Surface']); card.data.materials.append(mc)
    card.visible_camera = False; card.visible_shadow = False
# ---------------- camera
cam_d = bpy.data.cameras.new('cam'); cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
cam_d.clip_start = 0.002; cam_d.clip_end = 50.0
cam_d.sensor_fit = 'HORIZONTAL'; cam_d.sensor_width = 36.0; cam_d.lens = float(os.environ.get('LENS', '70'))
CP = tuple(float(v) for v in os.environ.get('CAMPOS', '0.075,-0.33,0.085').split(','))
TG = tuple(float(v) for v in os.environ.get('CAMTGT', '0.0,-0.075,0.004').split(','))
cam.location = CP
import mathutils
dvec = mathutils.Vector(TG) - mathutils.Vector(CP)
cam.rotation_euler = dvec.to_track_quat('-Z', 'Y').to_euler()
cam_d.dof.use_dof = True; cam_d.dof.focus_distance = dvec.length; cam_d.dof.aperture_fstop = float(os.environ.get('FSTOP', '2.0'))
cam_d.dof.aperture_blades = 0
sc.render.resolution_x = 1440; sc.render.resolution_y = 1080; sc.render.resolution_percentage = 100



# ---------------- optional window slit: the sun falls on the table only as a patch around the cups (darker surround);
# an opaque frame perpendicular to the sun, invisible to the camera, casting a soft-edged (0.53 deg sun) window patch.
if SCN.get('slit'):
    sw, sh, scx, scy, sdist = SCN['slit']        # hole width/height (m, in the frame plane), patch centre on the table, distance toward the sun
    sdir = mathutils.Vector((0.0, math.cos(math.radians(ELEV)), math.sin(math.radians(ELEV))))
    ctr = mathutils.Vector((scx, scy, 0.0)) + sdir * sdist
    bm = bmesh.new(); E = 3.0
    def q(x0, y0, x1, y1):
        vs = [bm.verts.new((x0, y0, 0)), bm.verts.new((x1, y0, 0)), bm.verts.new((x1, y1, 0)), bm.verts.new((x0, y1, 0))]
        bm.faces.new(vs)
    q(-E, -E, E, -sh / 2); q(-E, sh / 2, E, E); q(-E, -sh / 2, -sw / 2, sh / 2); q(sw / 2, -sh / 2, E, sh / 2)
    me = bpy.data.meshes.new('slit'); bm.to_mesh(me); bm.free()
    so = bpy.data.objects.new('slit', me); sc.collection.objects.link(so)
    so.location = ctr; so.rotation_euler = sdir.to_track_quat('Z', 'Y').to_euler()
    ms, Ns, Ls = mat('slit_black'); Ns['Principled BSDF'].inputs['Base Color'].default_value = (0.02, 0.02, 0.02, 1); so.data.materials.append(ms)
    so.visible_camera = False; so.visible_glossy = False; so.visible_transmission = False

# interior: Cycles renders the DIRECT sun (exact rim shadow, glaze highlight); the photon maps carry only light that was
# reflected by the glaze or refracted by the liquid (cup_photons nodirect=True). Path-traced caustics OFF so nothing is counted twice.
sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
import numpy as np
sc.render.image_settings.file_format = 'OPEN_EXR'; sc.render.image_settings.color_depth = '16'
cur = {}
def setmap(img, f):
    if not f or cur.get(id(img)) == f:
        return
    p = os.path.join(WD, f)
    img.image.filepath = p; img.image.reload(); img.image.colorspace_settings.name = 'Non-Color'; cur[id(img)] = f
for fr in JOB['frames']:
    out = os.path.join(WD, JOB['outdir'], 'f%04d.exr' % fr['f'])
    if os.path.exists(out):
        continue
    for ci, o in enumerate(cups):
        sfx = '' if ci == 0 else '2'
        setmap(o['imgs'][0], fr.get('wallmap' + sfx)); setmap(o['imgs'][1], fr.get('botmap' + sfx))
        hfile = fr.get('hgrid' + sfx)
        me = o['ltop'].data
        if hfile:
            Hg = np.load(os.path.join(WD, hfile)); ng = Hg.shape[0]; GR = float(fr.get('hgrid_r', rin(ZW)))
            for v, rest in zip(me.vertices, o['ltop_rest']):
                if abs(rest.z - ZW) > 1e-7:
                    continue
                u = (rest.x + GR) / (2 * GR) * (ng - 1); q = (rest.y + GR) / (2 * GR) * (ng - 1)
                iu = min(max(int(u), 0), ng - 2); iq = min(max(int(q), 0), ng - 2); fu = min(max(u - iu, 0), 1); fq = min(max(q - iq, 0), 1)
                hz = (Hg[iq, iu] * (1 - fu) + Hg[iq, iu + 1] * fu) * (1 - fq) + (Hg[iq + 1, iu] * (1 - fu) + Hg[iq + 1, iu + 1] * fu) * fq
                v.co = (rest.x, rest.y, rest.z + float(hz))
        else:
            for v, rest in zip(me.vertices, o['ltop_rest']):
                v.co = rest
        me.update()
        if ci == 1:
            c2 = fr.get('cup2', [5.0, 5.0, 0.0])      # parked off-set when a frame has only one cup
            for k in ('body', 'ltop'):
                o[k].location = (c2[0], c2[1], c2[2] if len(c2) > 2 else 0.0)
        g = float(fr.get('sun_gain', 1.0))
        o['P'][0].inputs['Emission Strength'].default_value = SUN_STRENGTH * g * MAPS * K_EMIT
        o['P'][1].inputs['Emission Strength'].default_value = SUN_STRENGTH * g * MAPS * K_EMIT
    sun.data.energy = SUN_STRENGTH * float(fr.get('sun_gain', 1.0))
    cam.location = fr['campos']
    dvec = mathutils.Vector(fr['camtgt']) - mathutils.Vector(fr['campos'])
    cam.rotation_euler = dvec.to_track_quat('-Z', 'Y').to_euler()
    cam_d.lens = fr.get('lens', 70.0)
    cam_d.dof.focus_distance = fr.get('focus', dvec.length); cam_d.dof.aperture_fstop = fr.get('fstop', 4.0)
    sc.cycles.samples = int(fr.get('spp', SPP))
    sc.render.resolution_percentage = int(JOB.get('pct', 100))
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print('FRAME', fr['f'], 'DONE', flush=True)
print('ALLDONE', flush=True)
