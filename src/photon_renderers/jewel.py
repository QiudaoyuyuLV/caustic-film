"""Shot 7 alt (f570-614): low sun through thick cast-glass blocks (ruby, cobalt, amber, emerald) on a windowsill
-> physically traced coloured caustics on the oak table and the plaster wall, coloured light shafts in dusty air.
Optics: Fresnel (exact, unpolarised), Snell refraction on hammered (bump-perturbed) faces, TIR, Beer-Lambert
absorption per RGB channel through the real path length. Everything is a pure function of the frame number."""
import sys, os, math, time, numpy as np, numba as nb
sys.path.insert(0, '/workspace/films/ARI-11_free_2min/src2')
import post
from scipy import ndimage
from PIL import Image

_RS = float(os.environ.get('RES', '1.0')); W, H = int(1440 * _RS), int(1080 * _RS)
F = int(sys.argv[1]) if len(sys.argv) > 1 else 590
OUT = sys.argv[2] if len(sys.argv) > 2 else f'../samples/J_f{F:04d}.png'
NPH = int(float(os.environ.get('NPH', '6e8')))
SKY0 = float(os.environ.get('SKY0', '0.02'))
BUMP = float(os.environ.get('BUMP', '0.10'))

WALLY = float(os.environ.get('WALLY', '-0.06'))
el = math.radians(float(os.environ.get('SUNEL', '17'))); az = math.radians(float(os.environ.get('SUNAZ', '-150')))
SUN = np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)])   # toward the sun
SUNC = np.array([1.0, 0.84, 0.66])
N_GLASS = 1.52
# blocks: cx, cy, half-width, half-thickness, half-height, rot(z), absorption 1/m (R,G,B)
#   ruby (selenium/gold), cobalt blue, amber (iron-sulphur), emerald (chrome), red-orange, teal
PAL = {  # Beer-Lambert absorption, 1/m (R, G, B), tuned to real cast-glass colourants
    'ruby': (2.0, 140., 160.), 'gold_pink': (4.0, 120., 15.), 'violet': (35., 110., 8.0), 'cobalt': (95., 40., 3.0),
    'emerald': (80., 5.0, 60.), 'amber': (3.0, 22., 120.), 'teal': (70., 6.0, 16.), 'citrine': (2.0, 6.0, 90.),
    'orange': (1.5, 40., 150.)}


def make_blocks(seed=11):
    rng = np.random.default_rng(seed)
    names = list(PAL)
    out = []
    rows = [(-0.55, 0.09, 0.15), (-0.48, 0.06, 0.11), (-0.42, 0.035, 0.075), (-0.36, 0.02, 0.045)]
    wts = {'ruby': 1.0, 'gold_pink': 1.0, 'violet': 1.3, 'cobalt': 1.6, 'emerald': 1.2, 'amber': 1.0, 'teal': 1.0, 'citrine': 1.1, 'orange': 0.6}
    pw = np.array([wts[n] for n in names]); pw /= pw.sum()
    last = None
    for ri, (yy, hmin, hmax) in enumerate(rows):
        x = -0.36 + rng.uniform(0, 0.03)
        while x < 0.36:
            hw = rng.uniform(0.013, 0.032); ht = rng.uniform(0.010, 0.024)
            hh = rng.uniform(hmin, hmax) * (0.55 if rng.random() < 0.25 else 1.0)
            nm = names[rng.choice(len(names), p=pw)]
            while nm == last:
                nm = names[rng.choice(len(names), p=pw)]
            last = nm
            out.append([x + hw, yy + rng.uniform(-0.012, 0.012), hw, ht, hh, rng.uniform(-0.3, 0.3), *PAL[nm]])
            x += 2 * hw + rng.uniform(0.001, 0.008)
    return np.array(out, np.float64)


PAL3 = {  # restrained cast-glass palette (1/m): warm-dominant, one cool accent
    'amber': (2.5, 16., 70.), 'honey': (1.5, 6.0, 38.), 'rose': (3.0, 45., 22.), 'smoke': (14., 17., 22.),
    'seagreen': (30., 4.0, 14.), 'cobalt': (60., 28., 2.5), 'ruby': (2.0, 90., 95.), 'clear': (0.6, 0.5, 0.8)}


def make_blocks3(seed=5):
    """two rows of thick dalle-de-verre slabs on the sill, few and large (not confetti)."""
    rng = np.random.default_rng(seed)
    seq = ['honey', 'amber', 'rose', 'clear', 'amber', 'seagreen', 'honey', 'ruby', 'amber', 'smoke', 'cobalt', 'honey']
    out = []
    x = -0.33; i = 0
    while x < 0.33:
        hw = rng.uniform(0.022, 0.040); ht = rng.uniform(0.013, 0.021); hh = rng.uniform(0.045, 0.105)
        nm = seq[i % len(seq)]; i += 1
        out.append([x + hw, -0.44 + rng.uniform(-0.006, 0.006), hw, ht, hh, rng.uniform(-0.12, 0.12), *PAL3[nm]])
        x += 2 * hw + rng.uniform(0.002, 0.009)
    x = -0.30; i = 5
    while x < 0.30:
        hw = rng.uniform(0.030, 0.050); ht = rng.uniform(0.012, 0.018); hh = rng.uniform(0.10, 0.16)
        nm = seq[(i * 7) % len(seq)]; i += 1
        out.append([x + hw, -0.505 + rng.uniform(-0.006, 0.006), hw, ht, hh, rng.uniform(-0.08, 0.08), *PAL3[nm]])
        x += 2 * hw + rng.uniform(0.003, 0.012)
    return np.array(out, np.float64)


JDESIGN = int(os.environ.get('JDESIGN', '3'))
DIRK = float(os.environ.get('DIRK', '1.0'))      # direct sun through the gaps between slabs (photons that touch no glass)
WINL = float(os.environ.get('WINL', '0.6'))      # the window itself, seen past the slabs (blown-out, foliage-masked)
SEEDK = float(os.environ.get('SEEDK', '1.0'))   # seed-sparkle gain; <1 when the lens is wide open (bokeh of 0.5 mm sparkles is pure sampling noise at 25 spp)
BLK = make_blocks3(int(os.environ.get('BSEED', '5'))) if JDESIGN == 3 else make_blocks(int(os.environ.get('BSEED', '11')))
TEXD = 0.0008
TX0, TX1, TY0, TY1 = -0.25, 0.75, -0.40, 0.6
TW = int((TX1 - TX0) / TEXD); TH = int((TY1 - TY0) / TEXD)
WX0, WX1, WZ0, WZ1 = -0.25, 0.75, 0.0, 0.6
WW = int((WX1 - WX0) / TEXD); WH = int((WZ1 - WZ0) / TEXD)


@nb.njit(inline='always', fastmath=True)
def hnoise(a, b, s):
    # gradient of a cast-glass surface: superposed gentle waves (wavelengths 0.9-4 cm) -> caustic cell networks
    gx = 0.0; gy = 0.0
    for i in range(7):
        ang = (s * 2.399 + i * 2.39996) % 6.2832
        lam = 0.040 / (1.0 + 0.55 * i)
        k = 6.2832 / lam
        kx = k * math.cos(ang); ky = k * math.sin(ang)
        ph = (s * 1.7 + i * 4.1) % 6.2832
        amp = (lam / 0.040) ** 1.6
        c = math.cos(kx * a + ky * b + ph) * amp
        gx += c * math.cos(ang); gy += c * math.sin(ang)
    return gx * 0.5, gy * 0.5


@nb.njit(inline='always', fastmath=True)
def box_hit(ox, oy, oz, dx, dy, dz, b, inside):
    c = math.cos(b[5]); s = math.sin(b[5])
    lx = (ox - b[0]) * c + (oy - b[1]) * s; ly = -(ox - b[0]) * s + (oy - b[1]) * c; lz = oz - b[4]
    ldx = dx * c + dy * s; ldy = -dx * s + dy * c; ldz = dz
    tn = -1e30; tf = 1e30; fn = -1; ff = -1
    for k in range(3):
        lo = lx if k == 0 else (ly if k == 1 else lz)
        ld = ldx if k == 0 else (ldy if k == 1 else ldz)
        hs = b[2] if k == 0 else (b[3] if k == 1 else b[4])
        if abs(ld) < 1e-12:
            if lo < -hs or lo > hs:
                return 1e30, -1
            continue
        t1 = (-hs - lo) / ld; t2 = (hs - lo) / ld
        f1 = 2 * k; f2 = 2 * k + 1
        if t1 > t2:
            tmp = t1; t1 = t2; t2 = tmp
            ti = f1; f1 = f2; f2 = ti
        if t1 > tn:
            tn = t1; fn = f1
        if t2 < tf:
            tf = t2; ff = f2
    if tn > tf or tf < 1e-7:
        return 1e30, -1
    if inside:
        return tf, ff
    if tn > 1e-7:
        return tn, fn
    return 1e30, -1


@nb.njit(inline='always', fastmath=True)
def face_normal(b, face, px, py, pz, bump):
    c = math.cos(b[5]); s = math.sin(b[5])
    k = face // 2; sg = 1.0 if face % 2 == 1 else -1.0
    if k == 0:
        nx = c * sg; ny = s * sg; nz = 0.0
    elif k == 1:
        nx = -s * sg; ny = c * sg; nz = 0.0
    else:
        nx = 0.0; ny = 0.0; nz = sg
    if bump > 0:
        lx = (px - b[0]) * c + (py - b[1]) * s; ly = -(px - b[0]) * s + (py - b[1]) * c
        sd = face * 7 + int(b[0] * 1000)
        if k == 0:
            gx, gy = hnoise(ly, pz, sd); tx = -s; ty = c
            nx += bump * gx * tx; ny += bump * gx * ty; nz += bump * gy
        elif k == 1:
            gx, gy = hnoise(lx, pz, sd); tx = c; ty = s
            nx += bump * gx * tx; ny += bump * gx * ty; nz += bump * gy
        else:
            gx, gy = hnoise(lx, ly, sd)
            nx += bump * (gx * c - gy * s); ny += bump * (gx * s + gy * c)
        l = math.sqrt(nx * nx + ny * ny + nz * nz); nx /= l; ny /= l; nz /= l
    return nx, ny, nz


@nb.njit(parallel=True, fastmath=True, cache=False)   # env globals: never cache
def trace(N, sun, BLK, n_g, bump, seed, nth, tabbuf, wallbuf, volbuf, vx_, wally):
    dx0 = -sun[0]; dy0 = -sun[1]; dz0 = -sun[2]
    ux = -dy0; uy = dx0; ul = math.sqrt(ux * ux + uy * uy); ux /= ul; uy /= ul
    vx = -dz0 * uy; vy = dz0 * ux; vz = dx0 * uy - dy0 * ux
    cx = 0.0; cy = -0.42; cz = 0.08
    WU = 0.72; HV = 0.34
    per = N // nth
    pw = WU * HV / (per * nth)
    TH_ = tabbuf.shape[1]; TW_ = tabbuf.shape[2]; WH_ = wallbuf.shape[1]; WW_ = wallbuf.shape[2]
    NVZ = volbuf.shape[1]; NVY = volbuf.shape[2]; NVX = volbuf.shape[3]
    for th in nb.prange(nth):
        np.random.seed(seed * 7919 + th)
        for i in range(per):
            a = (np.random.random() - 0.5) * WU; bb = (np.random.random() - 0.5) * HV
            ox = cx + a * ux + bb * vx - dx0 * 0.6; oy = cy + a * uy + bb * vy - dy0 * 0.6; oz = cz + bb * vz - dz0 * 0.6
            dx = dx0; dy = dy0; dz = dz0
            wr = 1.0; wg = 1.0; wb = 1.0
            inside = -1; touched = False
            for ev in range(14):
                tb = 1e30; bi = -1; fc = -1
                if inside >= 0:
                    tb, fc = box_hit(ox, oy, oz, dx, dy, dz, BLK[inside], True); bi = inside
                else:
                    for k in range(BLK.shape[0]):
                        tt, ff = box_hit(ox, oy, oz, dx, dy, dz, BLK[k], False)
                        if tt < tb:
                            tb = tt; bi = k; fc = ff
                tt_tab = -oz / dz if dz < -1e-9 else 1e30
                tt_wal = (wally - oy) / dy if dy > 1e-9 else 1e30
                tw = min(tt_tab, tt_wal)
                if inside < 0 and tw < tb:
                    if not touched:
                        wr = DIRK; wg = DIRK; wb = DIRK
                        if DIRK <= 0:
                            break
                    nst = 32
                    for q in range(nst):
                        s_ = (q + np.random.random()) / nst * tw
                        X = ox + dx * s_; Y = oy + dy * s_; Z = oz + dz * s_
                        ix = int((X - vx_[0]) / (vx_[1] - vx_[0]) * NVX)
                        iy = int((Y - vx_[2]) / (vx_[3] - vx_[2]) * NVY)
                        iz = int((Z - vx_[4]) / (vx_[5] - vx_[4]) * NVZ)
                        if 0 <= ix < NVX and 0 <= iy < NVY and 0 <= iz < NVZ:
                            e = pw * tw / nst
                            volbuf[th, iz, iy, ix, 0] += e * wr; volbuf[th, iz, iy, ix, 1] += e * wg; volbuf[th, iz, iy, ix, 2] += e * wb
                    if tt_tab < tt_wal:
                        X = ox + dx * tt_tab; Y = oy + dy * tt_tab
                        ix = int((X + 0.25) / 0.0008); iy = int((Y + 0.40) / 0.0008)
                        if 0 <= ix < TW_ and 0 <= iy < TH_:
                            tabbuf[th, iy, ix, 0] += pw * wr; tabbuf[th, iy, ix, 1] += pw * wg; tabbuf[th, iy, ix, 2] += pw * wb
                    else:
                        X = ox + dx * tt_wal; Z = oz + dz * tt_wal
                        ix = int((X + 0.25) / 0.0008); iz = int(Z / 0.0008)
                        if 0 <= ix < WW_ and 0 <= iz < WH_:
                            wallbuf[th, iz, ix, 0] += pw * wr; wallbuf[th, iz, ix, 1] += pw * wg; wallbuf[th, iz, ix, 2] += pw * wb
                    break
                if bi < 0:
                    break
                px = ox + dx * tb; py = oy + dy * tb; pz = oz + dz * tb
                if inside >= 0:
                    b = BLK[inside]
                    wr *= math.exp(-b[6] * tb); wg *= math.exp(-b[7] * tb); wb *= math.exp(-b[8] * tb)
                nx, ny, nz = face_normal(BLK[bi], fc, px, py, pz, bump)
                if inside >= 0:
                    n1 = n_g; n2 = 1.0
                else:
                    n1 = 1.0; n2 = n_g
                cosi = -(dx * nx + dy * ny + dz * nz)
                if cosi < 0:
                    nx = -nx; ny = -ny; nz = -nz; cosi = -cosi
                eta = n1 / n2
                k2 = 1 - eta * eta * (1 - cosi * cosi)
                if k2 < 0:
                    Fr = 1.0; cost = 0.0
                else:
                    cost = math.sqrt(k2)
                    rs = (n1 * cosi - n2 * cost) / (n1 * cosi + n2 * cost); rp = (n1 * cost - n2 * cosi) / (n1 * cost + n2 * cosi)
                    Fr = 0.5 * (rs * rs + rp * rp)
                if np.random.random() < Fr:
                    dx += 2 * cosi * nx; dy += 2 * cosi * ny; dz += 2 * cosi * nz
                else:
                    dx = eta * dx + (eta * cosi - cost) * nx; dy = eta * dy + (eta * cosi - cost) * ny; dz = eta * dz + (eta * cosi - cost) * nz
                    inside = bi if inside < 0 else -1
                    touched = True
                l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
                ox = px + dx * 1e-6; oy = py + dy * 1e-6; oz = pz + dz * 1e-6
                if pz < 0:
                    break


@nb.njit(inline='always', fastmath=True)
def oak(x, y):
    w = x * 15.0 + 1.6 * math.sin(y * 3.1 + 2.0 * math.sin(x * 9.0)) + 0.6 * math.sin(y * 11.0 + x * 4.0)
    band = (0.5 + 0.5 * math.sin(w * 6.2832)) ** 3
    fib = 0.5 + 0.5 * math.sin(x * 2300.0 + 3.0 * math.sin(y * 90.0) + 1.7 * math.sin(x * 610.0))
    a = 0.16 + 0.16 * band + 0.04 * fib
    return a * 1.05, a * 0.62, a * 0.33


@nb.njit(inline='always', fastmath=True)
def bil(T, u, v, c):
    Hh = T.shape[0]; Ww = T.shape[1]
    if u < 0 or v < 0 or u >= Ww - 1 or v >= Hh - 1:
        return 0.0
    iu = int(u); iv = int(v); fu = u - iu; fv = v - iv
    return (T[iv, iu, c] * (1 - fu) + T[iv, iu + 1, c] * fu) * (1 - fv) + (T[iv + 1, iu, c] * (1 - fu) + T[iv + 1, iu + 1, c] * fu) * fv


@nb.njit(inline='always', fastmath=True)
def plane_rad(cx_, cy_, cz_, ddx, ddy, ddz, tab, wal, wally, BLK, sunc):
    ttab = -cz_ / ddz if ddz < -1e-9 else 1e30
    twal = (wally - cy_) / ddy if ddy > 1e-9 else 1e30
    ts = min(ttab, twal)
    if ts > 1e29:
        return 0.0, 0.0, 0.0, False
    X = cx_ + ddx * ts; Y = cy_ + ddy * ts; Z = cz_ + ddz * ts
    occ = 1.0
    if ttab < twal:
        al0, al1, al2 = oak(X, Y)
        u = (X + 0.25) / 0.0008 - 0.5; v = (Y + 0.40) / 0.0008 - 0.5
        e0 = bil(tab, u, v, 0); e1 = bil(tab, u, v, 1); e2 = bil(tab, u, v, 2)
        for k in range(BLK.shape[0]):
            bk = BLK[k]
            dd = math.sqrt((X - bk[0]) ** 2 + (Y - bk[1]) ** 2) - max(bk[2], bk[3])
            if dd < 0.03:
                occ = min(occ, 0.35 + 0.65 * max(dd, 0.0) / 0.03)
    else:
        mott = 0.94 + 0.06 * math.sin(X * 37.0 + math.sin(Z * 23.0) * 2.0) * math.sin(Z * 29.0 + X * 5.0)
        al0 = 0.62 * mott; al1 = 0.58 * mott; al2 = 0.52 * mott
        u = (X + 0.25) / 0.0008 - 0.5; v = Z / 0.0008 - 0.5
        e0 = bil(wal, u, v, 0); e1 = bil(wal, u, v, 1); e2 = bil(wal, u, v, 2)
    amb = 0.010 * occ
    return al0 / math.pi * (e0 + amb) * sunc[0], al1 / math.pi * (e1 + amb) * sunc[1], al2 / math.pi * (e2 + amb) * sunc[2], True


@nb.njit(parallel=True, fastmath=True, cache=False)   # env globals: never cache
def view(cam, W, H, tab, wal, vol, vx_, BLK, n_g, bump, sun, sunc, wally, img, spp, sig_s):
    NVZ = vol.shape[0]; NVY = vol.shape[1]; NVX = vol.shape[2]
    g = 0.55
    q = int(math.sqrt(spp))
    for py in nb.prange(H):
        for px in range(W):
            ar = 0.0; ag = 0.0; ab = 0.0
            for s in range(spp):
                jx = ((s % q) + 0.5 + 0.45 * math.sin(px * 12.9898 + py * 78.233 + s * 3.1)) / q
                jy = ((s // q) + 0.5 + 0.45 * math.sin(px * 39.3468 + py * 11.135 + s * 7.7)) / q
                sx = (2 * (px + jx) / W - 1) * cam[12] * W / H; sy = (1 - 2 * (py + jy) / H) * cam[12]
                dx = cam[3] + sx * cam[6] + sy * cam[9]; dy = cam[4] + sx * cam[7] + sy * cam[10]; dz = cam[5] + sx * cam[8] + sy * cam[11]
                l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
                ox = cam[0]; oy = cam[1]; oz = cam[2]
                if cam[14] > 0:
                    # thin lens: golden-angle disc sample per subsample, rotated per pixel
                    fd = cam[13] / (dx * cam[3] + dy * cam[4] + dz * cam[5])
                    fpx = ox + dx * fd; fpy = oy + dy * fd; fpz = oz + dz * fd
                    rot = (math.sin(px * 12.9898 + py * 78.233) * 43758.5453) % 1.0 * 6.2832
                    rr_ = math.sqrt((s + 0.5) / spp) * cam[14]; an = s * 2.39996 + rot
                    lx_ = rr_ * math.cos(an); ly_ = rr_ * math.sin(an)
                    ox += lx_ * cam[6] + ly_ * cam[9]; oy += lx_ * cam[7] + ly_ * cam[10]; oz += lx_ * cam[8] + ly_ * cam[11]
                    dx = fpx - ox; dy = fpy - oy; dz = fpz - oz
                    l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
                r = 0.0; gg = 0.0; b = 0.0
                tb = 1e30; bi = -1; fc = -1
                for k in range(BLK.shape[0]):
                    tt, ff = box_hit(ox, oy, oz, dx, dy, dz, BLK[k], False)
                    if tt < tb:
                        tb = tt; bi = k; fc = ff
                tt_tab = -oz / dz if dz < -1e-9 else 1e30
                tt_wal = (wally - oy) / dy if dy > 1e-9 else 1e30
                tsurf = min(tt_tab, tt_wal)
                tend = min(tsurf, tb)
                mu = dx * sun[0] + dy * sun[1] + dz * sun[2]
                ph = (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * mu) ** 1.5)
                nst = 72; dt = min(tend, 3.0) / nst
                off = math.sin(px * 91.7 + py * 47.3 + s * 1.3) * 0.5 + 0.5
                for k in range(nst):
                    tt = (k + off) * dt
                    X = ox + dx * tt; Y = oy + dy * tt; Z = oz + dz * tt
                    fx = (X - vx_[0]) / (vx_[1] - vx_[0]) * NVX - 0.5
                    fy = (Y - vx_[2]) / (vx_[3] - vx_[2]) * NVY - 0.5
                    fz = (Z - vx_[4]) / (vx_[5] - vx_[4]) * NVZ - 0.5
                    if fx < 0 or fy < 0 or fz < 0 or fx >= NVX - 1 or fy >= NVY - 1 or fz >= NVZ - 1:
                        continue
                    ix = int(fx); iy = int(fy); iz = int(fz); u_ = fx - ix; v_ = fy - iy; w_ = fz - iz
                    for c in range(3):
                        v00 = vol[iz, iy, ix, c] * (1 - u_) + vol[iz, iy, ix + 1, c] * u_
                        v01 = vol[iz, iy + 1, ix, c] * (1 - u_) + vol[iz, iy + 1, ix + 1, c] * u_
                        v10 = vol[iz + 1, iy, ix, c] * (1 - u_) + vol[iz + 1, iy, ix + 1, c] * u_
                        v11 = vol[iz + 1, iy + 1, ix, c] * (1 - u_) + vol[iz + 1, iy + 1, ix + 1, c] * u_
                        e = sig_s * ph * ((v00 * (1 - v_) + v01 * v_) * (1 - w_) + (v10 * (1 - v_) + v11 * v_) * w_) * dt * sunc[c]
                        if c == 0:
                            r += e
                        elif c == 1:
                            gg += e
                        else:
                            b += e
                # full refraction chain through the glass (exact Fresnel split: reflection of the dim room, transmission onward)
                tr = 1.0; tg_ = 1.0; tb_ = 1.0
                cx_ = ox; cy_ = oy; cz_ = oz; ddx = dx; ddy = dy; ddz = dz
                ins = -1; went = False
                for ev in range(12):
                    tbk = 1e30; bik = -1; fck = -1
                    if ins >= 0:
                        tbk, fck = box_hit(cx_, cy_, cz_, ddx, ddy, ddz, BLK[ins], True); bik = ins
                    else:
                        for k in range(BLK.shape[0]):
                            tt, ff = box_hit(cx_, cy_, cz_, ddx, ddy, ddz, BLK[k], False)
                            if tt < tbk:
                                tbk = tt; bik = k; fck = ff
                    ttab = -cz_ / ddz if ddz < -1e-9 else 1e30
                    twal = (wally - cy_) / ddy if ddy > 1e-9 else 1e30
                    ts = min(ttab, twal)
                    if ins < 0 and (bik < 0 or ts < tbk):
                        if ts < 1e29:
                            p0, p1, p2, hit_ = plane_rad(cx_, cy_, cz_, ddx, ddy, ddz, tab, wal, wally, BLK, sunc)
                            r += tr * p0; gg += tg_ * p1; b += tb_ * p2
                        elif went or (WINL > 0 and ddy < -0.2 and ddz > -0.05):
                            cs = ddx * sun[0] + ddy * sun[1] + ddz * sun[2]
                            skyL = SKY0 + 6.0 * math.exp((cs - 1.0) / 0.003) + 1.2 * math.exp((cs - 1.0) / 0.04) + 0.12 * math.exp((cs - 1.0) / 0.25)
                            # the world outside, defocused through thick glass: soft foliage masses against bright sky
                            az_ = math.atan2(ddx, -ddy); el2 = math.asin(max(-1.0, min(1.0, ddz)))
                            fo = (math.sin(az_ * 9.0 + 1.3 * math.sin(el2 * 7.0)) + 0.8 * math.sin(az_ * 17.0 - el2 * 13.0 + 2.0) + 0.6 * math.sin(el2 * 23.0 + az_ * 5.0)) / 2.4
                            lv = min(1.0, max(0.0, (el2 + 0.05) / 0.25))
                            fm = 0.25 + 0.75 * (1.0 / (1.0 + math.exp(-(fo + 0.6 * lv - 0.2) * 5.0)))
                            skyL = skyL * fm
                            if not went:
                                # direct view of the window: an aperture x in [-0.36, 0.36], z < 0.34 at y = -0.62
                                tw_ = (-0.62 - cy_) / ddy; wx_ = cx_ + ddx * tw_; wz_ = cz_ + ddz * tw_
                                if abs(wx_) < 0.36 and wz_ < 0.34 and wz_ > 0.0:
                                    skyL = skyL * WINL
                                else:
                                    skyL = 0.0
                            r += tr * skyL * sunc[0]; gg += tg_ * skyL * sunc[1]; b += tb_ * skyL * sunc[2]
                        break
                    if bik < 0:
                        break
                    hx = cx_ + ddx * tbk; hy = cy_ + ddy * tbk; hz = cz_ + ddz * tbk
                    bb = BLK[bik]
                    if ins >= 0:
                        # seeds (tiny bubbles) in the cast glass catch the sun: hashed 2.5 mm cells along the path
                        nsb = 10
                        for q in range(nsb):
                            tq = (q + 0.5) / nsb * tbk
                            qx = cx_ + ddx * tq; qy = cy_ + ddy * tq; qz = cz_ + ddz * tq
                            gx_ = math.floor(qx / 0.0025); gy_ = math.floor(qy / 0.0025); gz_ = math.floor(qz / 0.0025)
                            hh = math.sin(gx_ * 127.1 + gy_ * 311.7 + gz_ * 74.7) * 43758.5453
                            hh = hh - math.floor(hh)
                            if hh < 0.0002:
                                bxc = (gx_ + 0.5) * 0.0025; byc = (gy_ + 0.5) * 0.0025; bzc = (gz_ + 0.5) * 0.0025
                                ddq = (qx - bxc) ** 2 + (qy - byc) ** 2 + (qz - bzc) ** 2
                                sp = SEEDK * 0.6 * math.exp(-ddq / (0.0005 ** 2)) * (tbk / nsb) / 0.0004
                                r += tr * sp * sunc[0] * math.exp(-bb[6] * 0.02); gg += tg_ * sp * sunc[1] * math.exp(-bb[7] * 0.02); b += tb_ * sp * sunc[2] * math.exp(-bb[8] * 0.02)
                        tr *= math.exp(-bb[6] * tbk); tg_ *= math.exp(-bb[7] * tbk); tb_ *= math.exp(-bb[8] * tbk)
                    nx, ny, nz = face_normal(bb, fck, hx, hy, hz, bump)
                    ci = -(ddx * nx + ddy * ny + ddz * nz)
                    if ci < 0:
                        nx = -nx; ny = -ny; nz = -nz; ci = -ci
                    n1 = n_g if ins >= 0 else 1.0; n2 = 1.0 if ins >= 0 else n_g
                    eta = n1 / n2; k2 = 1 - eta * eta * (1 - ci * ci)
                    if k2 < 0:
                        ddx += 2 * ci * nx; ddy += 2 * ci * ny; ddz += 2 * ci * nz
                    else:
                        ct = math.sqrt(k2)
                        rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct); rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
                        Fr = 0.5 * (rs * rs + rp * rp)
                        if ins < 0:
                            # outer reflection: dim warm room + a soft highlight of the sun glare
                            rx = ddx + 2 * ci * nx; ry = ddy + 2 * ci * ny; rz = ddz + 2 * ci * nz
                            crs = rx * sun[0] + ry * sun[1] + rz * sun[2]
                            env = 0.004 + 1.2 * math.exp((crs - 1.0) / 0.004)
                            q0, q1, q2, hq = plane_rad(hx + rx * 1e-6, hy + ry * 1e-6, hz + rz * 1e-6, rx, ry, rz, tab, wal, wally, BLK, sunc)
                            r += tr * Fr * (env * 1.0 + q0); gg += tg_ * Fr * (env * 0.86 + q1); b += tb_ * Fr * (env * 0.72 + q2)
                        tr *= (1 - Fr); tg_ *= (1 - Fr); tb_ *= (1 - Fr)
                        ddx = eta * ddx + (eta * ci - ct) * nx; ddy = eta * ddy + (eta * ci - ct) * ny; ddz = eta * ddz + (eta * ci - ct) * nz
                        ins = bik if ins < 0 else -1
                        went = True
                    l = math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz); ddx /= l; ddy /= l; ddz /= l
                    cx_ = hx + ddx * 1e-6; cy_ = hy + ddy * 1e-6; cz_ = hz + ddz * 1e-6
                ar += r; ag += gg; ab += b
            img[py, px, 0] = ar / spp; img[py, px, 1] = ag / spp; img[py, px, 2] = ab / spp


def make_cam(pos, target, fov):
    pos = np.asarray(pos, float); f = np.asarray(target, float) - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    return np.array([*pos, *f, *r, *u, math.tan(math.radians(fov) / 2), float(os.environ.get('FOCUS', '0.5')), float(os.environ.get('APER', '0'))])


if __name__ == '__main__':
    t0 = time.time()
    nth = 8
    MC = os.environ.get('MAPCACHE', '')
    if MC and os.path.exists(MC):
        z = np.load(MC); tab = z['tab']; wal = z['wal']; vol = z['vol']; VOLX = z['volx']
    else:
        tab = np.zeros((nth, TH, TW, 3), np.float32); wal = np.zeros((nth, WH, WW, 3), np.float32)
        VOLX = np.array([-0.40, 0.60, -0.60, WALLY, 0.0, 0.40])
        vol = np.zeros((nth, 64, 156, 150, 3), np.float32)
        chunk = int(1e8); nchunk = max(1, NPH // chunk)
        for c in range(nchunk):
            trace(chunk, SUN, BLK, N_GLASS, BUMP, c + 1, nth, tab, wal, vol, VOLX, WALLY)
            print('chunk', c, f'{time.time() - t0:.1f}s', flush=True)
        texel = TEXD * TEXD
        tab = tab.sum(0) / nchunk / texel; wal = wal.sum(0) / nchunk / texel
        vox = ((VOLX[1] - VOLX[0]) / 150) * ((VOLX[3] - VOLX[2]) / 156) * ((VOLX[5] - VOLX[4]) / 64)
        vol = vol.sum(0) / nchunk / vox
        tab = ndimage.gaussian_filter(tab, (0.9, 0.9, 0)); wal = ndimage.gaussian_filter(wal, (0.9, 0.9, 0))
        vol = ndimage.gaussian_filter(vol, (1.0, 1.0, 1.0, 0))
        if MC:
            np.savez(MC, tab=tab, wal=wal, vol=vol, volx=VOLX)
    # one-bounce diffuse interreflection (wall <-> table <-> room), very low-frequency: coloured fill out of the dark
    IND = float(os.environ.get('IND', '0.10'))
    if IND > 0:
        wi = ndimage.gaussian_filter(wal, (90, 90, 0), mode='constant') * 0.6 + wal.mean((0, 1)) * 0.4
        ti = ndimage.gaussian_filter(tab, (90, 90, 0), mode='constant') * 0.6 + tab.mean((0, 1)) * 0.4
        wal = wal + IND * (wi + ti.mean((0, 1)) * 0.5)
        tab = tab + IND * (ti + wal.mean((0, 1)) * 0.5)
    print('photons', time.time() - t0, 'max', tab.max(), wal.max(), flush=True)
    tp = post.grade(tab[::-3, ::3] * 0.25, 1.0); wp = post.grade(wal[::-3, ::3] * 0.25, 1.0)
    Image.fromarray((np.concatenate([wp, tp], 0) * 255).astype(np.uint8)).save(OUT.replace('.png', '_maps.png'))
    cp = [float(v) for v in os.environ.get('CAMPOS', '0.62,-0.62,0.20').split(',')]
    ct = [float(v) for v in os.environ.get('CAMTGT', '0.18,0.05,0.05').split(',')]
    cam = make_cam(cp, ct, float(os.environ.get('FOV', '50')))
    img = np.zeros((H, W, 3), np.float32)
    t1 = time.time()
    view(cam, W, H, tab, wal, vol, VOLX, BLK, N_GLASS, BUMP, SUN, SUNC, WALLY, img, int(os.environ.get('SPP', '9')), float(os.environ.get('SIGS', '0.55')))
    print('view', time.time() - t1, flush=True)
    np.save(OUT.replace('.png', '_lin.npy'), img)
    ex = float(os.environ.get('EXP', '1.0'))
    disp = post.grade(post.bloom2(img, 1.4), exposure=ex, sat=1.0, lift_teal=0.0, warm_hi=0.0)
    disp = post.grain(disp, F, 0.011)
    Image.fromarray((np.clip(disp, 0, 1) * 255 + 0.5).astype(np.uint8)).save(OUT)
    print('ok', OUT)
