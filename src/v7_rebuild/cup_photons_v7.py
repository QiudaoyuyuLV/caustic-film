"""CAUSTIC v7: Physical spectral photon tracer for porcelain tea bowls (L02, L03, L09) and sessile water drop (L10).

Outputs 32-bit float linear HDR irradiance .npy arrays (unit: normal sun irradiance = 1.0):
  - maps/cup_still_bot.npy, maps/cup_still_wall.npy       (L02, L09)
  - maps/cup_ripple_bot.npy, maps/cup_ripple_wall.npy     (L03 swallowtail/butterfly)
  - maps/drop_caustic.npy                                 (L10 droplet focal caustic on oak)
"""
import os
import sys
import math
import time
import numpy as np
import numba as nb
from scipy import ndimage

MAPS_DIR = r"E:\ARI11_caustic\v7_rebuild\maps"

# Shared porcelain bowl geometry (meters) - MUST match render_porcelain_lookdev.py bit-for-bit
# Classic nephroid heart requires nearly vertical inner wall (BS=0.03) and shallow depth (ZW=0.020)
ZB = 0.006
ZR = 0.052
A = 0.046
BS = 0.03
ZW = 0.020
RB = A
NGL = 1.50
NW = 1.333

TDB = 0.0001       # bottom texel = 0.1 mm -> 880x880
NUW = 2400         # angular bins around wall
TDZ = 0.0001       # vertical wall texel = 0.1 mm -> 460 rows

# Pale clear tea absorption (1/m): crisp light golden-amber transparency
TEA_CLEAR = (0.35, 0.85, 1.95)


def spectral_weights_and_ior(nbins, nd_ref=1.333, abbe_v=55.0):
    """Return wavelengths (m), Cauchy IOR array, and warm-sun CIE linear sRGB weights summing to warm white."""
    lams = (np.arange(nbins) + 0.5) / nbins * 300e-9 + 400e-9
    l_nm = lams * 1e9

    def g(x, mu, s1, s2):
        return np.where(x < mu, np.exp(-0.5 * ((x - mu) / s1) ** 2), np.exp(-0.5 * ((x - mu) / s2) ** 2))

    X = 1.056 * g(l_nm, 599.8, 37.9, 31.0) + 0.362 * g(l_nm, 442.0, 16.0, 26.7) - 0.065 * g(l_nm, 501.1, 20.4, 26.2)
    Y = 0.821 * g(l_nm, 568.8, 46.9, 40.5) + 0.286 * g(l_nm, 530.9, 16.3, 31.1)
    Z = 1.217 * g(l_nm, 437.0, 11.8, 36.0) + 0.681 * g(l_nm, 459.0, 26.0, 13.8)
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.clip((M @ np.stack([X, Y, Z])).T, 0.0, None)
    # Normalize spectral weights so equal-energy sum across all bins equals [1.0, 1.0, 1.0]
    # (Sun tint is applied cleanly by the Blender sun & shader so there's zero double tinting)
    rgb /= rgb.sum(axis=0, keepdims=True)
    # Cauchy dispersion: n(lam) = A + B / lam_um^2
    B_c = (nd_ref - 1.0) / abbe_v / 1.91
    A_c = nd_ref - B_c / (0.5876 ** 2)
    nls = A_c + B_c / ((lams * 1e6) ** 2)
    return nls.astype(np.float64), rgb.astype(np.float64)


@nb.njit(inline="always", fastmath=True)
def fres(ci, n1, n2):
    s2 = (n1 / n2) ** 2 * (1.0 - ci * ci)
    if s2 >= 1.0:
        return 1.0, 0.0
    ct = math.sqrt(1.0 - s2)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    return 0.5 * (rs * rs + rp * rp), ct


@nb.njit(inline="always", fastmath=True)
def cone_hit(ox, oy, oz, dx, dy, dz):
    k0 = A - BS * ZB
    a = dx * dx + dy * dy - BS * BS * dz * dz
    rz = k0 + BS * oz
    b = 2.0 * (ox * dx + oy * dy - BS * dz * rz)
    c = ox * ox + oy * oy - rz * rz
    best = 1e30
    if abs(a) < 1e-14:
        if abs(b) > 1e-14:
            t = -c / b
            if t > 2e-6:
                z = oz + dz * t
                if ZB <= z <= ZR and (k0 + BS * z) > 0.0:
                    best = t
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            for t in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
                if t > 2e-6 and t < best:
                    z = oz + dz * t
                    if ZB <= z <= ZR and (k0 + BS * z) > 0.0:
                        best = t
    return best


@nb.njit(parallel=True, fastmath=True, cache=False)
def trace_cup(N, sun, seed, nth, bot, wal, G, GR, tea, zw, n_water, cw, nodirect, require_wall_bounce):
    dx0 = -sun[0]
    dy0 = -sun[1]
    dz0 = -sun[2]
    RR = A + BS * (ZR - ZB)
    area = math.pi * RR * RR
    per = N // nth
    pw = area * (-dz0) / (per * nth)
    NB = bot.shape[1]
    NZ = wal.shape[1]
    NU = wal.shape[2]
    NGg = G.shape[0]
    for th in nb.prange(nth):
        np.random.seed(seed * 7919 + th)
        for _ in range(per):
            rr = RR * math.sqrt(np.random.random())
            aa = 2.0 * math.pi * np.random.random()
            ox = rr * math.cos(aa)
            oy = rr * math.sin(aa)
            oz = ZR
            dx = dx0
            dy = dy0
            dz = dz0
            w = 1.0
            inw = False
            touched_wall = False
            path_w = 0.0
            for ev in range(10):
                if w < 1e-4:
                    break
                tc = cone_hit(ox, oy, oz, dx, dy, dz)
                tw_ = 1e30
                if (not inw) and dz < 0.0 and oz > zw:
                    tw_ = (zw - oz) / dz
                elif inw and dz > 0.0:
                    tw_ = (zw - oz) / dz
                tb = (ZB - oz) / dz if dz < 0.0 else 1e30
                tt = min(tc, tw_, tb)
                if tt > 1e29:
                    break
                px = ox + dx * tt
                py = oy + dy * tt
                pz = oz + dz * tt
                if inw:
                    path_w += tt
                if tt == tb:
                    if px * px + py * py <= RB * RB:
                        ix = int((px + RB) / TDB)
                        iy = int((py + RB) / TDB)
                        ok_dep = (not (nodirect and ev == 0)) and (touched_wall or not require_wall_bounce)
                        if 0 <= ix < NB and 0 <= iy < NB and ok_dep:
                            e = pw * w
                            if inw:
                                bot[th, iy, ix, 0] += e * cw[0] * math.exp(-tea[0] * path_w)
                                bot[th, iy, ix, 1] += e * cw[1] * math.exp(-tea[1] * path_w)
                                bot[th, iy, ix, 2] += e * cw[2] * math.exp(-tea[2] * path_w)
                            else:
                                bot[th, iy, ix, 0] += e * cw[0]
                                bot[th, iy, ix, 1] += e * cw[1]
                                bot[th, iy, ix, 2] += e * cw[2]
                    break
                if tt == tw_:
                    nx = 0.0
                    ny = 0.0
                    nz = 1.0
                    if NGg > 1:
                        gu = (px + GR) / (2.0 * GR) * (NGg - 1)
                        gv = (py + GR) / (2.0 * GR) * (NGg - 1)
                        if 0.0 <= gu < NGg - 1 and 0.0 <= gv < NGg - 1:
                            iu = int(gu)
                            iv = int(gv)
                            fu = gu - iu
                            fv = gv - iv
                            sx = (G[iv, iu, 0] * (1.0 - fu) + G[iv, iu + 1, 0] * fu) * (1.0 - fv) + (G[iv + 1, iu, 0] * (1.0 - fu) + G[iv + 1, iu + 1, 0] * fu) * fv
                            sy = (G[iv, iu, 1] * (1.0 - fu) + G[iv, iu + 1, 1] * fu) * (1.0 - fv) + (G[iv + 1, iu, 1] * (1.0 - fu) + G[iv + 1, iu + 1, 1] * fu) * fv
                            nx = -sx
                            ny = -sy
                            nl = math.sqrt(nx * nx + ny * ny + 1.0)
                            nx /= nl
                            ny /= nl
                            nz = 1.0 / nl
                    ci = -(dx * nx + dy * ny + dz * nz)
                    if ci < 0.0:
                        nx = -nx
                        ny = -ny
                        nz = -nz
                        ci = -ci
                    n1 = n_water if inw else 1.0
                    n2 = 1.0 if inw else n_water
                    R, ct = fres(ci, n1, n2)
                    if inw:
                        w *= R
                        dx += 2.0 * ci * nx
                        dy += 2.0 * ci * ny
                        dz += 2.0 * ci * nz
                    else:
                        w *= (1.0 - R)
                        eta = n1 / n2
                        dx = eta * dx + (eta * ci - ct) * nx
                        dy = eta * dy + (eta * ci - ct) * ny
                        dz = eta * dz + (eta * ci - ct) * nz
                        inw = True
                    l = math.sqrt(dx * dx + dy * dy + dz * dz)
                    dx /= l
                    dy /= l
                    dz /= l
                    ox = px + dx * 1e-6
                    oy = py + dy * 1e-6
                    oz = pz + dz * 1e-6
                    continue
                # Glaze wall reflection/absorption
                rr_ = math.sqrt(px * px + py * py) + 1e-12
                nx = -px / rr_
                ny = -py / rr_
                nz = BS
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                nx /= nl
                ny /= nl
                nz /= nl
                ci = -(dx * nx + dy * ny + dz * nz)
                if ci < 0.0:
                    nx = -nx
                    ny = -ny
                    nz = -nz
                    ci = -ci
                R, _ = fres(ci, n_water if inw else 1.0, NGL)
                ang = math.atan2(py, px)
                iu = int((ang + math.pi) / (2.0 * math.pi) * NU) % NU
                iz = int((pz - ZB) / TDZ)
                if 0 <= iz < NZ and not (nodirect and ev == 0) and (touched_wall or not require_wall_bounce):
                    dep = pw * w * (1.0 - R)
                    if inw:
                        wal[th, iz, iu, 0] += dep * cw[0] * math.exp(-tea[0] * path_w)
                        wal[th, iz, iu, 1] += dep * cw[1] * math.exp(-tea[1] * path_w)
                        wal[th, iz, iu, 2] += dep * cw[2] * math.exp(-tea[2] * path_w)
                    else:
                        wal[th, iz, iu, 0] += dep * cw[0]
                        wal[th, iz, iu, 1] += dep * cw[1]
                        wal[th, iz, iu, 2] += dep * cw[2]
                touched_wall = True
                w *= R
                dx += 2.0 * ci * nx
                dy += 2.0 * ci * ny
                dz += 2.0 * ci * nz
                l = math.sqrt(dx * dx + dy * dy + dz * dz)
                dx /= l
                dy /= l
                dz /= l
                ox = px + dx * 1e-6
                oy = py + dy * 1e-6
                oz = pz + dz * 1e-6


def build_ripple_slope(GR=0.058, N=384):
    """Crisp off-center capillary ripple field creating swallowtail & butterfly caustics inside the bowl."""
    xs = np.linspace(-GR, GR, N)
    X, Y = np.meshgrid(xs, xs)
    # Off-center drop impact near (-0.008, -0.006) with smooth wall taper
    rr_cen = np.sqrt(X * X + Y * Y)
    wall_taper = np.clip(1.0 - np.maximum(0.0, (rr_cen - 0.042) / 0.012), 0.0, 1.0)
    wall_taper = wall_taper * wall_taper * (3.0 - 2.0 * wall_taper)
    r1 = np.sqrt((X + 0.008) ** 2 + (Y + 0.004) ** 2 + 1e-9)
    env1 = np.exp(-((r1 - 0.016) / 0.012) ** 2)
    env2 = np.exp(-((r1 - 0.029) / 0.014) ** 2)
    k1 = 2.0 * math.pi / 0.0072
    k2 = 2.0 * math.pi / 0.0054
    h = (0.00046 * env1 * np.cos(k1 * r1 - 0.4) + 0.00024 * env2 * np.cos(k2 * r1 + 0.9)) * wall_taper
    h += 0.00012 * np.exp(-((r1 - 0.021) / 0.013) ** 2) * np.cos(3.0 * np.arctan2(Y + 0.004, X + 0.008) + k1 * r1 * 0.5) * wall_taper
    dx = np.gradient(h, xs[1] - xs[0], axis=1)
    dy = np.gradient(h, xs[1] - xs[0], axis=0)
    G = np.stack([dx, dy], axis=-1).astype(np.float64)
    return G, h.astype(np.float32)


def run_cup_photons(name_prefix, elev=20.0, azim=0.0, N_total=320_000_000, nbins=12, rippled=False):
    t0 = time.time()
    e = math.radians(elev)
    a = math.radians(azim)
    sun = np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)], dtype=np.float64)
    nth = min(16, os.cpu_count() or 8)
    NB = int(round(2.0 * RB / TDB))
    NZ = int(round((ZR - ZB) / TDZ))
    bot = np.zeros((nth, NB, NB, 3), dtype=np.float32)
    wal = np.zeros((nth, NZ, NUW, 3), dtype=np.float32)

    if rippled:
        GR = 0.058
        G, hfield = build_ripple_slope(GR=GR, N=384)
        np.save(os.path.join(MAPS_DIR, f"{name_prefix}_ripple_height.npy"), hfield)
    else:
        GR = 0.0
        G = np.zeros((1, 1, 2), dtype=np.float64)

    nls, cws = spectral_weights_and_ior(nbins, nd_ref=NW, abbe_v=55.0)
    per_bin = N_total // nbins
    tea = np.array(TEA_CLEAR, dtype=np.float64)

    for b in range(nbins):
        trace_cup(per_bin, sun, 100 + b * 37 + (7 if rippled else 0), nth, bot, wal, G, GR, tea, ZW, float(nls[b]), cws[b], True, not rippled)

    bot_img = bot.sum(axis=0) / (TDB * TDB)
    z = ZB + (np.arange(NZ) + 0.5) * TDZ
    rz = A + BS * (z - ZB)
    cell = (2.0 * math.pi * rz / NUW)[:, None] * TDZ * math.sqrt(1.0 + BS * BS)
    wal_img = wal.sum(axis=0) / cell[..., None]

    # Gentle anti-aliasing filter (0.9 px) keeping caustics razor-sharp
    bot_img = ndimage.gaussian_filter(bot_img, (0.9, 0.9, 0)).astype(np.float32)
    wal_img = ndimage.gaussian_filter(wal_img, (0.9, 0.9, 0), mode=("nearest", "wrap", "nearest")).astype(np.float32)

    np.save(os.path.join(MAPS_DIR, f"{name_prefix}_bot.npy"), bot_img)
    np.save(os.path.join(MAPS_DIR, f"{name_prefix}_wall.npy"), wal_img)
    print(
        f"[cup_photons] {name_prefix} done in {time.time()-t0:.1f}s | "
        f"bot mean={bot_img.mean():.3f} p99={np.percentile(bot_img,99):.3f} max={bot_img.max():.3f} | "
        f"wal max={wal_img.max():.3f}"
    )


@nb.njit(parallel=True, fastmath=True, cache=False)
def trace_drop(N, sun, da, theta_rad, n_drop, seed, nth, buf, cw, span):
    """Exact spherical-cap water droplet caustic tracer onto z=0 plane (perpendicular emission disk)."""
    Rs = da / math.sin(theta_rad)
    hcap = Rs * (1.0 - math.cos(theta_rad))
    cz = hcap - Rs   # sphere center z (negative)
    dx0 = -sun[0]
    dy0 = -sun[1]
    dz0 = -sun[2]
    # Build orthonormal basis (u, v) perpendicular to sun
    ux = -dy0
    uy = dx0
    ul = math.sqrt(ux * ux + uy * uy)
    if ul < 1e-9:
        ux, uy, uz = 1.0, 0.0, 0.0
    else:
        ux /= ul; uy /= ul; uz = 0.0
    vx = dy0 * uz - dz0 * uy
    vy = dz0 * ux - dx0 * uz
    vz = dx0 * uy - dy0 * ux
    # Emit photons over disk perpendicular to sun centered on the droplet dome
    R_emit = Rs * 1.15
    area = math.pi * R_emit * R_emit
    per = N // nth
    pw = area / (per * nth)
    H_ = buf.shape[1]
    W_ = buf.shape[2]
    texel = (2.0 * span) / W_
    for th in nb.prange(nth):
        np.random.seed(seed * 7919 + th)
        for _ in range(per):
            rr = R_emit * math.sqrt(np.random.random())
            aa = 2.0 * math.pi * np.random.random()
            pu = rr * math.cos(aa)
            pv = rr * math.sin(aa)
            ox = pu * ux + pv * vx - dx0 * 0.04
            oy = pu * uy + pv * vy - dy0 * 0.04
            oz = hcap * 0.5 + pu * uz + pv * vz - dz0 * 0.04
            # Intersect ray with sphere (x^2 + y^2 + (z - cz)^2 = Rs^2)
            ocx = ox
            ocy = oy
            ocz = oz - cz
            b = 2.0 * (ocx * dx0 + ocy * dy0 + ocz * dz0)
            c = ocx * ocx + ocy * ocy + ocz * ocz - Rs * Rs
            disc = b * b - 4.0 * c
            if disc <= 0.0:
                continue
            t_in = (-b - math.sqrt(disc)) * 0.5
            if t_in <= 0.0:
                continue
            px = ox + dx0 * t_in
            py = oy + dy0 * t_in
            pz = oz + dz0 * t_in
            if pz <= 0.00002:
                continue
            # Enter droplet
            nx = px / Rs
            ny = py / Rs
            nz = (pz - cz) / Rs
            ci = -(dx0 * nx + dy0 * ny + dz0 * nz)
            if ci <= 0.0:
                continue
            R1, ct1 = fres(ci, 1.0, n_drop)
            eta1 = 1.0 / n_drop
            dx = eta1 * dx0 + (eta1 * ci - ct1) * nx
            dy = eta1 * dy0 + (eta1 * ci - ct1) * ny
            dz = eta1 * dz0 + (eta1 * ci - ct1) * nz
            l = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx /= l; dy /= l; dz /= l
            w = 1.0 - R1
            # Inside droplet: either hit table directly (z=0) or exit sphere back surface first
            for _bounce in range(3):
                t_tab = -pz / dz if dz < -1e-9 else 1e30
                # Exit sphere
                ocx = px; ocy = py; ocz = pz - cz
                b2 = 2.0 * (ocx * dx + ocy * dy + ocz * dz)
                c2 = ocx * ocx + ocy * ocy + ocz * ocz - Rs * Rs
                d2 = b2 * b2 - 4.0 * c2
                t_sph = (-b2 + math.sqrt(max(0.0, d2))) * 0.5 if d2 > 0.0 else 1e30
                if t_tab <= t_sph:
                    hx = px + dx * t_tab
                    hy = py + dy * t_tab
                    ix = int((hx + span) / texel)
                    iy = int((hy + span) / texel)
                    if 0 <= ix < W_ and 0 <= iy < H_:
                        e = pw * w
                        buf[th, iy, ix, 0] += e * cw[0]
                        buf[th, iy, ix, 1] += e * cw[1]
                        buf[th, iy, ix, 2] += e * cw[2]
                    break
                # Hit sphere from inside
                px = px + dx * t_sph
                py = py + dy * t_sph
                pz = pz + dz * t_sph
                if pz <= 0.00002:
                    break
                nx = -px / Rs
                ny = -py / Rs
                nz = -(pz - cz) / Rs
                ci2 = -(dx * nx + dy * ny + dz * nz)
                R2, ct2 = fres(ci2, n_drop, 1.0)
                if R2 >= 1.0:
                    # Total internal reflection inside droplet
                    dx += 2.0 * ci2 * nx
                    dy += 2.0 * ci2 * ny
                    dz += 2.0 * ci2 * nz
                    l = math.sqrt(dx * dx + dy * dy + dz * dz)
                    dx /= l; dy /= l; dz /= l
                    continue
                # Transmit out into air and hit table z=0
                eta2 = n_drop
                dx = eta2 * dx + (eta2 * ci2 - ct2) * nx
                dy = eta2 * dy + (eta2 * ci2 - ct2) * ny
                dz = eta2 * dz + (eta2 * ci2 - ct2) * nz
                l = math.sqrt(dx * dx + dy * dy + dz * dz)
                dx /= l; dy /= l; dz /= l
                w *= (1.0 - R2)
                if dz < -1e-6:
                    t_tab2 = -pz / dz
                    hx = px + dx * t_tab2
                    hy = py + dy * t_tab2
                    ix = int((hx + span) / texel)
                    iy = int((hy + span) / texel)
                    if 0 <= ix < W_ and 0 <= iy < H_:
                        e = pw * w
                        buf[th, iy, ix, 0] += e * cw[0]
                        buf[th, iy, ix, 1] += e * cw[1]
                        buf[th, iy, ix, 2] += e * cw[2]
                break


def run_drop_photons(elev=24.0, azim=-115.0, da=0.0055, theta_deg=78.0, span=0.026, res=1024, N_total=192_000_000, nbins=24):
    t0 = time.time()
    e = math.radians(elev)
    a = math.radians(azim)
    sun = np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)], dtype=np.float64)
    nth = min(16, os.cpu_count() or 8)
    buf = np.zeros((nth, res, res, 3), dtype=np.float32)
    nls, cws = spectral_weights_and_ior(nbins, nd_ref=1.333, abbe_v=36.0)
    per_bin = N_total // nbins
    th_rad = math.radians(theta_deg)
    for b in range(nbins):
        trace_drop(per_bin, sun, da, th_rad, float(nls[b]), 500 + b * 29, nth, buf, cws[b], span)
    texel = (2.0 * span) / res
    img = buf.sum(axis=0) / (texel * texel)
    img = ndimage.gaussian_filter(img, (0.65, 0.65, 0)).astype(np.float32)
    np.save(os.path.join(MAPS_DIR, "drop_caustic.npy"), img)
    print(f"[drop_photons] done in {time.time()-t0:.1f}s | max={img.max():.3f} p995={np.percentile(img, 99.5):.3f}")


if __name__ == "__main__":
    os.makedirs(MAPS_DIR, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    # azim=160, elev=26 puts the full blazing nephroid heart on the FAR (+Y) side of the bowl floor, 100% visible to camera!
    if which in ("all", "still"):
        run_cup_photons("cup_still", elev=26.0, azim=160.0, N_total=320_000_000, nbins=12, rippled=False)
    if which in ("all", "ripple"):
        run_cup_photons("cup_ripple", elev=26.0, azim=160.0, N_total=320_000_000, nbins=12, rippled=True)
    # elev=18, theta=98 makes the hydrophobic droplet a ball-lens focusing a blazing rainbow caustic crescent right beside its shadow
    if which in ("all", "drop"):
        run_drop_photons(elev=18.0, azim=-112.0, da=0.0052, theta_deg=98.0, span=0.026, res=1024, N_total=192_000_000, nbins=24)
