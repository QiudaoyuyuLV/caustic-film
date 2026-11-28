"""CAUSTIC v7: Architectural dalle-de-verre cast-glass chapel photon tracer (for L07 & L08).

Curated 4-jewel architectural palette (Venetian Amber, Deep Prussian Cobalt, Warm Carnelian Ruby, Deep Sea-Emerald)
arranged as 14 thick beveled hammered-glass slabs set inside a recessed stone window embrasure on the left wall.
Traces physical Snell + Fresnel + Beer-Lambert paths onto:
  - Right hand-troweled lime-plaster wall (y = WALLY, x in [WX0, WX1], z in [WZ0, WZ1]) -> maps/chapel_wall_caustic.npy
  - Pale oak floor (z = 0, x in [TX0, TX1], y in [TY0, TY1]) -> maps/chapel_floor_caustic.npy
Also exports exact slab definitions -> maps/chapel_slabs.npy so Blender builds the identical 3D beveled slabs!
"""
import os
import math
import time
import numpy as np
import numba as nb
from scipy import ndimage

MAPS_DIR = r"E:\ARI11_caustic\v7_rebuild\maps"

# Architectural coordinates (meters) - MUST match render_chapel_lookdev.py bit-for-bit
# Window aperture is on the left/back-left wall at y = -0.52 (facing +Y into the chapel room)
# Sun shines from -Y, -X, +Z -> into +Y, +X, -Z onto the right lime-plaster wall at x = WALL_X and floor z = 0
WALL_X = 0.56
SUN_EL = 18.5
SUN_AZ = -128.0   # direction TOWARD sun: negative X, negative Y, positive Z -> light travels +X, +Y, -Z!
N_GLASS = 1.52
BUMP = 0.085

# Floor caustic bounds (XY at z=0)
TX0, TX1, TY0, TY1 = -0.50, 0.56, -0.60, 0.70
TEXD = 0.0006   # 0.6 mm texel
# Right plaster wall caustic bounds (YZ at x=WALL_X)
WY0, WY1, WZ0, WZ1 = -0.55, 0.75, 0.0, 0.78

# Curated 4-jewel architectural glass Beer-Lambert absorption (1/m for R, G, B)
# Tuned for ~3.2 cm thick slabs so colors are saturated, jewel-like, and never KTV neon
PAL_ARCH = {
    "amber":   (1.2,  14.0, 82.0),
    "cobalt":  (78.0, 26.0,  1.8),
    "ruby":    (1.4,  92.0, 105.0),
    "emerald": (68.0,  3.5,  38.0),
    "honey":   (1.0,  5.5,  32.0),
}


def build_curated_slabs():
    """Return (N, 9) array: [cx, cy, cz, hx, hy, hz, abs_r, abs_g, abs_b] in world space.
    Arranged in a 2-tier architectural lancet/grid window at y = -0.52, x in [-0.40, -0.02], z in [0.10, 0.58].
    Note: slabs sit between stone mullions (2 cm stone bars) for genuine architectural weight.
    """
    slabs = []
    # Lower tier (4 wide tall blocks), middle tier (5), upper tier (5)
    # Placed at y = -0.52 (thickness hy ~ 0.016 -> 3.2 cm thick)
    layout = [
        # (x0, x1, z0, z1, hy, color)
        (-0.42, -0.32, 0.08, 0.27, 0.017, "cobalt"),
        (-0.30, -0.21, 0.08, 0.27, 0.016, "amber"),
        (-0.19, -0.10, 0.08, 0.27, 0.018, "ruby"),
        (-0.08,  0.02, 0.08, 0.27, 0.016, "emerald"),

        (-0.42, -0.34, 0.29, 0.44, 0.016, "honey"),
        (-0.32, -0.23, 0.29, 0.44, 0.018, "ruby"),
        (-0.21, -0.12, 0.29, 0.44, 0.017, "cobalt"),
        (-0.10,  0.02, 0.29, 0.44, 0.016, "amber"),

        (-0.42, -0.31, 0.46, 0.60, 0.017, "emerald"),
        (-0.29, -0.20, 0.46, 0.60, 0.016, "cobalt"),
        (-0.18, -0.08, 0.46, 0.60, 0.017, "honey"),
        (-0.06,  0.02, 0.46, 0.60, 0.016, "ruby"),
    ]
    cy = -0.52
    for (x0, x1, z0, z1, hy, cname) in layout:
        cx = 0.5 * (x0 + x1)
        cz = 0.5 * (z0 + z1)
        hx = 0.5 * (x1 - x0)
        hz = 0.5 * (z1 - z0)
        slabs.append([cx, cy, cz, hx, hy, hz, *PAL_ARCH[cname]])
    return np.array(slabs, dtype=np.float64)


@nb.njit(inline="always", fastmath=True)
def hnoise(a, b, s):
    """Organic kiln-cast hammered glass wave gradient (wavelengths 1.2 - 5.5 cm)."""
    gx = 0.0
    gy = 0.0
    for i in range(6):
        ang = (s * 2.399 + i * 2.39996) % 6.2832
        lam = 0.052 / (1.0 + 0.55 * i)
        k = 6.2832 / lam
        kx = k * math.cos(ang)
        ky = k * math.sin(ang)
        ph = (s * 1.7 + i * 4.1) % 6.2832
        amp = (lam / 0.052) ** 1.5
        c = math.cos(kx * a + ky * b + ph) * amp
        gx += c * math.cos(ang)
        gy += c * math.sin(ang)
    return gx * 0.55, gy * 0.55


@nb.njit(inline="always", fastmath=True)
def box_hit_aa(ox, oy, oz, dx, dy, dz, b, inside):
    lx = ox - b[0]
    ly = oy - b[1]
    lz = oz - b[2]
    tn = -1e30
    tf = 1e30
    fn = -1
    ff = -1
    for k in range(3):
        lo = lx if k == 0 else (ly if k == 1 else lz)
        ld = dx if k == 0 else (dy if k == 1 else dz)
        hs = b[3] if k == 0 else (b[4] if k == 1 else b[5])
        if abs(ld) < 1e-12:
            if lo < -hs or lo > hs:
                return 1e30, -1
            continue
        t1 = (-hs - lo) / ld
        t2 = (hs - lo) / ld
        f1 = 2 * k
        f2 = 2 * k + 1
        if t1 > t2:
            t1, t2 = t2, t1
            f1, f2 = f2, f1
        if t1 > tn:
            tn = t1
            fn = f1
        if t2 < tf:
            tf = t2
            ff = f2
    if tn > tf or tf < 1e-7:
        return 1e30, -1
    if inside:
        return tf, ff
    if tn > 1e-7:
        return tn, fn
    return 1e30, -1


@nb.njit(inline="always", fastmath=True)
def face_normal_aa(b, face, px, py, pz, bump, slab_idx):
    k = face // 2
    sg = 1.0 if face % 2 == 1 else -1.0
    nx = sg if k == 0 else 0.0
    ny = sg if k == 1 else 0.0
    nz = sg if k == 2 else 0.0
    if bump > 0.0 and k == 1:
        # Hammered relief primarily on the front/back cast glass faces
        lx = px - b[0]
        lz = pz - b[2]
        gx, gy = hnoise(lx, lz, face * 7 + slab_idx * 13 + 3)
        nx += bump * gx
        nz += bump * gy
        l = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx /= l
        ny /= l
        nz /= l
    return nx, ny, nz


@nb.njit(parallel=True, fastmath=True, cache=False)
def trace_chapel(N, sun, BLK, n_g, bump, seed, nth, floor_buf, wall_buf, wall_x):
    dx0 = -sun[0]
    dy0 = -sun[1]
    dz0 = -sun[2]
    # Emit over window opening x in [-0.45, 0.05], z in [0.06, 0.62] at y = -0.52
    x_min, x_max = -0.45, 0.05
    z_min, z_max = 0.06, 0.62
    area = (x_max - x_min) * (z_max - z_min)
    per = N // nth
    # Window flux is area * (sun . +Y) -> sun[1] is negative so (-sun[1]) = dy0 > 0
    pw = area * dy0 / (per * nth)

    FH = floor_buf.shape[1]
    FW = floor_buf.shape[2]
    WH = wall_buf.shape[1]
    WW = wall_buf.shape[2]

    for th in nb.prange(nth):
        np.random.seed(seed * 7919 + th)
        for _ in range(per):
            tx = x_min + np.random.random() * (x_max - x_min)
            tz = z_min + np.random.random() * (z_max - z_min)
            # Start just before y = -0.52 along incoming sun direction
            ox = tx - dx0 * 0.20
            oy = -0.52 - dy0 * 0.20
            oz = tz - dz0 * 0.20
            dx = dx0
            dy = dy0
            dz = dz0
            wr = 1.0
            wg = 1.0
            wb = 1.0
            inside = -1
            touched = False
            for _ev in range(12):
                tb = 1e30
                bi = -1
                fc = -1
                if inside >= 0:
                    tb, fc = box_hit_aa(ox, oy, oz, dx, dy, dz, BLK[inside], True)
                    bi = inside
                else:
                    for k in range(BLK.shape[0]):
                        tt, ff = box_hit_aa(ox, oy, oz, dx, dy, dz, BLK[k], False)
                        if tt < tb:
                            tb = tt
                            bi = k
                            fc = ff
                tt_flr = -oz / dz if dz < -1e-9 else 1e30
                tt_wal = (wall_x - ox) / dx if dx > 1e-9 else 1e30
                tw = min(tt_flr, tt_wal)
                if inside < 0 and tw < tb:
                    if not touched:
                        # Mullions block direct gaps; only refracted/glass light paints the caustics
                        break
                    if tt_flr < tt_wal:
                        X = ox + dx * tt_flr
                        Y = oy + dy * tt_flr
                        ix = int((X - TX0) / TEXD)
                        iy = int((Y - TY0) / TEXD)
                        if 0 <= ix < FW and 0 <= iy < FH:
                            floor_buf[th, iy, ix, 0] += pw * wr
                            floor_buf[th, iy, ix, 1] += pw * wg
                            floor_buf[th, iy, ix, 2] += pw * wb
                    else:
                        Y = oy + dy * tt_wal
                        Z = oz + dz * tt_wal
                        iy = int((Y - WY0) / TEXD)
                        iz = int((Z - WZ0) / TEXD)
                        if 0 <= iy < WW and 0 <= iz < WH:
                            wall_buf[th, iz, iy, 0] += pw * wr
                            wall_buf[th, iz, iy, 1] += pw * wg
                            wall_buf[th, iz, iy, 2] += pw * wb
                    break
                if bi < 0:
                    break
                px = ox + dx * tb
                py = oy + dy * tb
                pz = oz + dz * tb
                if inside >= 0:
                    b = BLK[inside]
                    wr *= math.exp(-b[6] * tb)
                    wg *= math.exp(-b[7] * tb)
                    wb *= math.exp(-b[8] * tb)
                nx, ny, nz = face_normal_aa(BLK[bi], fc, px, py, pz, bump, bi)
                n1 = n_g if inside >= 0 else 1.0
                n2 = 1.0 if inside >= 0 else n_g
                cosi = -(dx * nx + dy * ny + dz * nz)
                if cosi < 0.0:
                    nx = -nx; ny = -ny; nz = -nz; cosi = -cosi
                eta = n1 / n2
                k2 = 1.0 - eta * eta * (1.0 - cosi * cosi)
                if k2 < 0.0:
                    Fr = 1.0; cost = 0.0
                else:
                    cost = math.sqrt(k2)
                    rs = (n1 * cosi - n2 * cost) / (n1 * cosi + n2 * cost)
                    rp = (n1 * cost - n2 * cosi) / (n1 * cost + n2 * cosi)
                    Fr = 0.5 * (rs * rs + rp * rp)
                if np.random.random() < Fr:
                    dx += 2.0 * cosi * nx; dy += 2.0 * cosi * ny; dz += 2.0 * cosi * nz
                else:
                    dx = eta * dx + (eta * cosi - cost) * nx
                    dy = eta * dy + (eta * cosi - cost) * ny
                    dz = eta * dz + (eta * cosi - cost) * nz
                    inside = bi if inside < 0 else -1
                    touched = True
                l = math.sqrt(dx * dx + dy * dy + dz * dz)
                dx /= l; dy /= l; dz /= l
                ox = px + dx * 1e-6
                oy = py + dy * 1e-6
                oz = pz + dz * 1e-6
                if pz < 0.0:
                    break


def run_chapel_photons(N_total=360_000_000):
    os.makedirs(MAPS_DIR, exist_ok=True)
    t0 = time.time()
    el = math.radians(SUN_EL)
    az = math.radians(SUN_AZ)
    sun = np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)], dtype=np.float64)
    slabs = build_curated_slabs()
    np.save(os.path.join(MAPS_DIR, "chapel_slabs.npy"), slabs)

    FW = int(round((TX1 - TX0) / TEXD))
    FH = int(round((TY1 - TY0) / TEXD))
    WW = int(round((WY1 - WY0) / TEXD))
    WH = int(round((WZ1 - WZ0) / TEXD))
    nth = min(16, os.cpu_count() or 8)

    floor_buf = np.zeros((nth, FH, FW, 3), dtype=np.float32)
    wall_buf = np.zeros((nth, WH, WW, 3), dtype=np.float32)

    chunk = 120_000_000
    nch = max(1, N_total // chunk)
    for c in range(nch):
        trace_chapel(chunk, sun, slabs, N_GLASS, BUMP, 200 + c * 31, nth, floor_buf, wall_buf, WALL_X)
        print(f"[chapel] chunk {c+1}/{nch} {time.time()-t0:.1f}s", flush=True)

    texel = TEXD * TEXD
    floor_img = ndimage.gaussian_filter(floor_buf.sum(axis=0) / texel, (1.1, 1.1, 0)).astype(np.float32)
    wall_img = ndimage.gaussian_filter(wall_buf.sum(axis=0) / texel, (1.1, 1.1, 0)).astype(np.float32)

    np.save(os.path.join(MAPS_DIR, "chapel_floor_caustic.npy"), floor_img)
    np.save(os.path.join(MAPS_DIR, "chapel_wall_caustic.npy"), wall_img)
    print(f"[chapel] done in {time.time()-t0:.1f}s | floor max={floor_img.max():.3f} | wall max={wall_img.max():.3f}")


if __name__ == "__main__":
    run_chapel_photons()
