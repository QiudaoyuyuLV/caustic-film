"""Shots 4-6 (f240-569): pool-scale caustic net, freeze, refractive-index sweep (colour birth at f540).
Generalised from frameC.py (approved C sample). One process renders a frame range; every frame is a pure function of f."""
import sys, os, math, time, numpy as np, numba as nb
sys.path.insert(0, '/workspace/films/ARI-11_free_2min/src2')
import oceanfft as O, post
from PIL import Image
from scipy import ndimage

_RS = float(os.environ.get('RES', '1.0')); W, H = int(1440 * _RS), int(1080 * _RS)
DEPTH = 1.15
RMS = float(os.environ.get('RMS', '0.010'))
L = 4.0; NS = 1024
NT = 4096
NV, NZ = 320, 40
SKYR = float(os.environ.get('SKYR', '0.16'))
SUNK = float(os.environ.get('SUNK', '1.0'))
CLOUD = float(os.environ.get('CLOUD', '0.6'))
WALLK = float(os.environ.get('WALLK', '0.32'))
FPK = float(os.environ.get('FPK', '1.0'))

# ---------- spectral basis: CIE-ish colour matching -> linear sRGB (Wyman et al. 2013 analytic fit)
def cie(l):
    l = l * 1e9
    def g(x, mu, s1, s2):
        return np.where(x < mu, np.exp(-0.5 * ((x - mu) / s1) ** 2), np.exp(-0.5 * ((x - mu) / s2) ** 2))
    X = 1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2)
    Y = 0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1)
    Z = 1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8)
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    return (M @ np.stack([X, Y, Z])).T
NB_ = 12
lams = (np.arange(NB_) + 0.5) / NB_ * 300e-9 + 400e-9
rgbw = np.clip(cie(lams), 0, None)          # no negative lobes: out-of-gamut spectral colours are clipped, not over-saturated
sun_spd = 1.0 + 0.25 * (lams - 400e-9) / 300e-9          # slightly warm sun
rgbw = rgbw * sun_spd[:, None]
rgbw /= rgbw.sum(0, keepdims=True) / np.array([1.0, 0.82, 0.62])  # white point -> warm sun colour

oc = O.OceanFFT(NS, L, wind=float(os.environ.get('WIND', '0.8')), wind_dir=(0.6, 1.0), rms=RMS, seed=11)
KMAX = float(os.environ.get('KMAX', '110'))
oc.h0[np.sqrt(oc.KX ** 2 + oc.KZ ** 2) > KMAX] = 0; oc.h0m[np.sqrt(oc.KX ** 2 + oc.KZ ** 2) > KMAX] = 0

SUN = np.array([0.12, 0.42, 0.90]); SUN /= np.linalg.norm(SUN)   # toward the sun (x, y, z up)


@nb.njit(parallel=True, fastmath=True, cache=False)   # env-driven module globals are compile-time constants: never cache
def photons(HF, L, n, sun, depth, NT, NV, NZ, sub, seed, tex, vol, cw, ab):
    NSs = HF.shape[0]
    dx0 = -sun[0]; dy0 = -sun[1]; dz0 = -sun[2]
    M = NSs * sub
    pw = 1.0 / (sub * sub) * (NT / NSs) ** 2 * (-dz0)   # irradiance ratio per texel (flat surface -> cos)
    for j in nb.prange(M):
        for i in range(M):
            hsh = (i * 73856093) ^ (j * 19349663) ^ (seed * 83492791)
            hsh = (hsh ^ (hsh >> 13)) * 1274126177
            hsh = hsh ^ (hsh >> 16)
            r1 = (hsh & 0xFFFF) / 65536.0; r2 = ((hsh >> 16) & 0xFFFF) / 65536.0
            u = (i + r1) / sub
            v = (j + r2) / sub
            iu = int(u) % NSs; iv = int(v) % NSs; fu = u - int(u); fv = v - int(v)
            iu2 = (iu + 1) % NSs; iv2 = (iv + 1) % NSs
            gx = (HF[iv, iu, 1] * (1 - fu) + HF[iv, iu2, 1] * fu) * (1 - fv) + (HF[iv2, iu, 1] * (1 - fu) + HF[iv2, iu2, 1] * fu) * fv
            gy = (HF[iv, iu, 2] * (1 - fu) + HF[iv, iu2, 2] * fu) * (1 - fv) + (HF[iv2, iu, 2] * (1 - fu) + HF[iv2, iu2, 2] * fu) * fv
            hh = (HF[iv, iu, 0] * (1 - fu) + HF[iv, iu2, 0] * fu) * (1 - fv) + (HF[iv2, iu, 0] * (1 - fu) + HF[iv2, iu2, 0] * fu) * fv
            nx = -gx; ny = -gy; nz = 1.0
            nl = math.sqrt(nx * nx + ny * ny + nz * nz); nx /= nl; ny /= nl; nz /= nl
            x0 = u / NSs * L; y0 = v / NSs * L
            cosi = -(dx0 * nx + dy0 * ny + dz0 * nz)
            eta = 1.0 / n
            k = 1 - eta * eta * (1 - cosi * cosi)
            cost = math.sqrt(k)
            # Fresnel transmittance (unpolarised)
            rs = (cosi - n * cost) / (cosi + n * cost); rp = (cost - n * cosi) / (cost + n * cosi)
            T = 1 - 0.5 * (rs * rs + rp * rp)
            tx = eta * dx0 + (eta * cosi - cost) * nx
            ty = eta * dy0 + (eta * cosi - cost) * ny
            tz = eta * dz0 + (eta * cosi - cost) * nz
            # floor
            s = (depth + hh) / -tz
            fx = x0 + tx * s; fy = y0 + ty * s
            ix = int(math.floor(fx / L * NT)) % NT; iy = int(math.floor(fy / L * NT)) % NT
            e = pw * T
            tex[iy, ix, 0] += e * cw[0] * math.exp(-ab[0] * s); tex[iy, ix, 1] += e * cw[1] * math.exp(-ab[1] * s); tex[iy, ix, 2] += e * cw[2] * math.exp(-ab[2] * s)
            # volume slices (z from surface down to floor)
            for kz in range(NZ):
                zz = (kz + 0.5) / NZ * depth
                s2 = (zz + hh) / -tz
                vx = x0 + tx * s2; vy = y0 + ty * s2
                jx = int(math.floor(vx / L * NV)) % NV; jy = int(math.floor(vy / L * NV)) % NV
                ev = e * (NV / NT) ** 2
                vol[kz, jy, jx, 0] += ev * cw[0] * math.exp(-ab[0] * s2); vol[kz, jy, jx, 1] += ev * cw[1] * math.exp(-ab[1] * s2); vol[kz, jy, jx, 2] += ev * cw[2] * math.exp(-ab[2] * s2)



XW0 = -0.45; XW1 = 3.95     # side walls of the pool (x), lane stripe at x = LANE
LANE = 1.62
TILE = 0.125


@nb.njit(inline='always', fastmath=True)
def grout(u, foot, w):
    """filtered grout coverage for tiles of period TILE along one axis (no aliasing at distance)."""
    q = u / TILE
    d = abs(q - math.floor(q + 0.5)) * TILE          # distance to the nearest joint
    s = max(foot, w)
    near = max(0.0, 1.0 - d / s) * (w / s)
    far = 2.0 * w / TILE
    m = min(1.0, max(0.0, (foot / TILE - 0.25) / 0.5))
    return near * (1 - m) + far * m


@nb.njit(inline='always', fastmath=True)
def floor_alb(x, y, foot):
    # pale glazed pool tile (12.5 cm) with grey grout, one dark lane stripe along y
    a = 0.66 + 0.035 * (math.sin(x * 23.0 + 3.0 * math.sin(y * 17.0)) * math.sin(y * 29.0 + 2.0 * math.sin(x * 13.0)))
    if abs(x - LANE) < 0.125:
        a = 0.10 + 0.02 * math.sin(y * 31.0)
    gx = grout(x, foot, 0.004); gy = grout(y, foot, 0.004)
    gc = min(1.0, gx + gy)
    return a * (1 - gc) + 0.32 * gc


@nb.njit(inline='always', fastmath=True)
def wall_alb(y, z, foot):
    a = 0.62 + 0.03 * math.sin(y * 19.0 + 2.0 * math.sin(z * 23.0))
    if z > -0.20:
        a = 0.14        # dark tile band under the waterline (pool coping)
    gx = grout(y, foot, 0.004); gy = grout(z, foot, 0.004)
    gc = min(1.0, gx + gy)
    return a * (1 - gc) + 0.30 * gc


@nb.njit(inline='always', fastmath=True)
def samp_vol(vol, L, depth, x, y, z, c):
    NZ = vol.shape[0]; NV = vol.shape[1]
    fz = (-z) / depth * NZ - 0.5
    fz = min(max(fz, 0.0), NZ - 1.001)
    kz = int(fz); wz = fz - kz
    u = x / L * NV - 0.5; v = y / L * NV - 0.5
    iu = int(math.floor(u)); iv = int(math.floor(v)); fu = u - iu; fv = v - iv
    a0 = iu % NV; a1 = (iu + 1) % NV; b0 = iv % NV; b1 = (iv + 1) % NV
    e = 0.0
    for kk in range(2):
        zz = kz + kk; wk = wz if kk == 1 else 1 - wz
        e += wk * ((vol[zz, b0, a0, c] * (1 - fu) + vol[zz, b0, a1, c] * fu) * (1 - fv) + (vol[zz, b1, a0, c] * (1 - fu) + vol[zz, b1, a1, c] * fu) * fv)
    return e


@nb.njit(inline='always', fastmath=True)
def samp_mip(M, L, x, y, c, foot):
    # foot: footprint in metres -> level
    N = M.shape[1]
    lv = math.log2(max(1.0, foot / (L / N)))
    if lv > M.shape[0] - 1.001:
        lv = M.shape[0] - 1.001
    l0 = int(lv); w = lv - l0
    return samp_tex(M[l0], L, x, y, c) * (1 - w) + samp_tex(M[l0 + 1], L, x, y, c) * w


@nb.njit(inline='always', fastmath=True)
def samp_tex(tex, L, x, y, c):
    N = tex.shape[0]
    u = x / L * N - 0.5; v = y / L * N - 0.5
    iu = int(math.floor(u)); iv = int(math.floor(v)); fu = u - iu; fv = v - iv
    a = iu % N; b = (iu + 1) % N; cc = iv % N; d = (iv + 1) % N
    return (tex[cc, a, c] * (1 - fu) + tex[cc, b, c] * fu) * (1 - fv) + (tex[d, a, c] * (1 - fu) + tex[d, b, c] * fu) * fv


@nb.njit(parallel=True, fastmath=True, cache=False)   # env-driven module globals are compile-time constants: never cache
def view(cam, W, H, tex, vol, L, depth, sunw, img, seed, HF, n, sig_t, sig_s, sun_air):
    pix = 2 * cam[12] / H
    NZ = vol.shape[0]; NV = vol.shape[1]
    g = 0.75
    for py in nb.prange(H):
        for px in range(W):
            acc0 = 0.0; acc1 = 0.0; acc2 = 0.0
            for s in range(16):
                jx = ((s % 4) + ((px * 73 + py * 151 + s * 17 + seed) % 97) / 97.0) / 4
                jy = ((s // 4) + ((px * 41 + py * 89 + s * 29 + seed) % 89) / 89.0) / 4
                sx = (2 * (px + jx) / W - 1) * cam[12] * W / H
                sy = (1 - 2 * (py + jy) / H) * cam[12]
                dx = cam[3] + sx * cam[6] + sy * cam[9]
                dy = cam[4] + sx * cam[7] + sy * cam[10]
                dz = cam[5] + sx * cam[8] + sy * cam[11]
                l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
                sh = ((s * 7 + (px * 3 + py * 5) % 16) % 16 + 0.5) / 16 - 0.5
                ox = cam[0] + cam[13] * sh; oy = cam[1] + cam[14] * sh; oz = cam[2] + cam[15] * sh
                # distance to floor (z=-depth) or to the surface (z~0)
                if dz < -1e-4:
                    tf = (-depth - oz) / dz
                elif dz > 1e-4:
                    tf = (0.0 - oz) / dz
                else:
                    tf = 40.0
                tf = min(tf, 40.0)
                hitw = False
                if dx < -1e-5:
                    tw = (XW0 - ox) / dx
                    if tw > 0 and tw < tf:
                        tf = tw; hitw = True
                elif dx > 1e-5:
                    tw = (XW1 - ox) / dx
                    if tw > 0 and tw < tf:
                        tf = tw; hitw = True
                mu = dx * sunw[0] + dy * sunw[1] + dz * sunw[2]     # cos(angle) between light propagation (-sunw) and the reversed view ray
                # two-lobe phase function for clear pool water: a tight forward halo + a broad weak lobe
                ph = 0.55 * (1 - 0.92 * 0.92) / (4 * math.pi * (1 + 0.92 * 0.92 - 2 * 0.92 * mu) ** 1.5) + 0.45 * (1 - 0.3 * 0.3) / (4 * math.pi * (1 + 0.3 * 0.3 - 2 * 0.3 * mu) ** 1.5)
                nst = 140
                dt = tf / nst
                r = 0.0; gg = 0.0; b = 0.0
                tr0 = 1.0; tr1 = 1.0; tr2 = 1.0
                off = ((px * 13 + py * 7 + s * 5 + seed) % 64) / 64.0
                for k in range(nst):
                    t = (k + off) * dt
                    x = ox + dx * t; y = oy + dy * t; z = oz + dz * t
                    fz = (-z) / depth * NZ - 0.5
                    if fz < 0:
                        fz = 0.0
                    if fz > NZ - 1.001:
                        fz = NZ - 1.001
                    kz = int(fz); wz = fz - kz
                    u = x / L * NV - 0.5; v = y / L * NV - 0.5
                    iu = int(math.floor(u)); iv = int(math.floor(v)); fu = u - iu; fv = v - iv
                    a0 = iu % NV; a1 = (iu + 1) % NV; b0 = iv % NV; b1 = (iv + 1) % NV
                    e0 = 0.0; e1 = 0.0; e2 = 0.0
                    for kk in range(2):
                        zz = kz + kk; wk = wz if kk == 1 else 1 - wz
                        e0 += wk * ((vol[zz, b0, a0, 0] * (1 - fu) + vol[zz, b0, a1, 0] * fu) * (1 - fv) + (vol[zz, b1, a0, 0] * (1 - fu) + vol[zz, b1, a1, 0] * fu) * fv)
                        e1 += wk * ((vol[zz, b0, a0, 1] * (1 - fu) + vol[zz, b0, a1, 1] * fu) * (1 - fv) + (vol[zz, b1, a0, 1] * (1 - fu) + vol[zz, b1, a1, 1] * fu) * fv)
                        e2 += wk * ((vol[zz, b0, a0, 2] * (1 - fu) + vol[zz, b0, a1, 2] * fu) * (1 - fv) + (vol[zz, b1, a0, 2] * (1 - fu) + vol[zz, b1, a1, 2] * fu) * fv)
                    att = math.exp(-sig_t[0] * (depth + z) * 0.0)   # path from surface to point already in photon energy
                    r += tr0 * sig_s * ph * e0 * dt; gg += tr1 * sig_s * ph * e1 * dt; b += tr2 * sig_s * ph * e2 * dt
                    tr0 *= math.exp(-sig_t[0] * dt); tr1 *= math.exp(-sig_t[1] * dt); tr2 *= math.exp(-sig_t[2] * dt)
                if hitw:
                    x = ox + dx * tf; y = oy + dy * tf; z = oz + dz * tf
                    ft = tf * pix / max(0.05, abs(dx))
                    al = wall_alb(y, z, ft) / math.pi * WALLK
                    r += tr0 * al * samp_vol(vol, L, depth, x, y, z, 0); gg += tr1 * al * samp_vol(vol, L, depth, x, y, z, 1); b += tr2 * al * samp_vol(vol, L, depth, x, y, z, 2)
                elif dz < -1e-4 and tf < 40.0:
                    x = ox + dx * tf; y = oy + dy * tf
                    ft = tf * pix / max(0.02, -dz)
                    al = floor_alb(x, y, ft) / math.pi
                    r += tr0 * al * samp_mip(tex, L, x, y, 0, ft); gg += tr1 * al * samp_mip(tex, L, x, y, 1, ft); b += tr2 * al * samp_mip(tex, L, x, y, 2, ft)
                elif dz > 1e-4 and tf < 40.0:
                    # underside of the frozen surface: Fresnel / total internal reflection of the lit floor, Snell window
                    x = ox + dx * tf; y = oy + dy * tf
                    ft = tf * pix / max(0.02, dz)
                    gx = samp_mip(HF, L, x, y, 1, ft); gy = samp_mip(HF, L, x, y, 2, ft)
                    nx = -gx; ny = -gy; nz = 1.0; nl = math.sqrt(nx * nx + ny * ny + 1.0); nx /= nl; ny /= nl; nz /= nl
                    ci = dx * nx + dy * ny + dz * nz
                    k = 1 - n * n * (1 - ci * ci)
                    if k <= 0:
                        R = 1.0
                    else:
                        ct = math.sqrt(k)
                        rs = (n * ci - ct) / (n * ci + ct); rp = (n * ct - ci) / (n * ct + ci)
                        R = 0.5 * (rs * rs + rp * rp)
                    rx = dx - 2 * ci * nx; ry = dy - 2 * ci * ny; rz = dz - 2 * ci * nz
                    if rz < -1e-3:
                        t2 = (-depth) / rz
                        x2 = x + rx * t2; y2 = y + ry * t2
                        f2 = (tf + t2) * pix / max(0.05, -rz) + ft * 6.0 + t2 * 0.015
                        if FPK > 0:
                            # ray-differential footprint: surface curvature fans the reflected rays out over the floor
                            hx = max(ft, 1e-4)
                            gxa = samp_mip(HF, L, x + hx, y, 1, ft); gya = samp_mip(HF, L, x + hx, y, 2, ft)
                            gxb = samp_mip(HF, L, x, y + hx, 1, ft); gyb = samp_mip(HF, L, x, y + hx, 2, ft)
                            dn = math.sqrt((gxa - gx) ** 2 + (gya - gy) ** 2 + (gxb - gx) ** 2 + (gyb - gy) ** 2) * ft / hx
                            f2 += FPK * 2.0 * t2 * dn / max(0.05, -rz)
                        a2 = floor_alb(x2, y2, ft * 2.0 + t2 * pix + (f2 - ((tf + t2) * pix / max(0.05, -rz) + ft * 6.0 + t2 * 0.015))) / math.pi
                        r += tr0 * R * a2 * math.exp(-sig_t[0] * t2) * samp_mip(tex, L, x2, y2, 0, f2); gg += tr1 * R * a2 * math.exp(-sig_t[1] * t2) * samp_mip(tex, L, x2, y2, 1, f2); b += tr2 * R * a2 * math.exp(-sig_t[2] * t2) * samp_mip(tex, L, x2, y2, 2, f2)
                    # transmitted sky inside the Snell window (radiance is boosted by n^2 entering the denser medium)
                    # transmitted sky inside the Snell window: refract the ray out into the air, look up the sky there
                    # (radiance x n^2 entering the denser medium); sky = soft gradient + the sun disk and aureole
                    if k > 0:
                        ct = math.sqrt(k)
                        ax = n * dx + (ct - n * ci) * nx; ay = n * dy + (ct - n * ci) * ny; az = n * dz + (ct - n * ci) * nz
                        al = math.sqrt(ax * ax + ay * ay + az * az); ax /= al; ay /= al; az /= al
                        cs = ax * sun_air[0] + ay * sun_air[1] + az * sun_air[2]
                        hz = 1.0 - max(az, 0.0)
                        base = SKYR * (0.55 + 0.75 * hz * hz)
                        if CLOUD > 0 and az > 0.05:
                            # fair-weather cumulus seen through the Snell window (gives the refraction something to distort)
                            qx = ax / az * 1.3; qy = ay / az * 1.3
                            cn = (math.sin(qx * 2.1 + 1.7 * math.sin(qy * 1.3 + 0.4)) + 0.7 * math.sin(qy * 3.7 - 1.1 * math.sin(qx * 2.9))
                                  + 0.45 * math.sin(qx * 7.3 + qy * 5.1 + 2.0) + 0.3 * math.sin(qx * 13.1 - qy * 11.7)) / 2.45
                            cv = 1.0 / (1.0 + math.exp(-(cn - 0.15) * 7.0))
                            base = base * (1.0 - CLOUD * 0.35) + CLOUD * cv * SKYR * 2.6 * min(1.0, az * 3.0)
                        sunl = SUNK * 300.0 * math.exp((cs - 1.0) / 0.00006) + 0.5 * math.exp((cs - 1.0) / 0.003) + 0.06 * math.exp((cs - 1.0) / 0.05)
                        tw = (1 - R) * n * n
                        r += tr0 * tw * (base * 0.80 + sunl * 1.0); gg += tr1 * tw * (base * 0.86 + sunl * 0.84); b += tr2 * tw * (base * 0.96 + sunl * 0.66)
                acc0 += r; acc1 += gg; acc2 += b
            img[py, px, 0] = acc0 / 16; img[py, px, 1] = acc1 / 16; img[py, px, 2] = acc2 / 16


def make_cam(pos, target, fov, roll=0.0):
    pos = np.asarray(pos, float); f = np.asarray(target, float) - pos; f /= np.linalg.norm(f)
    up0 = np.array([0, 0, 1.0]); r = np.cross(f, up0); r /= np.linalg.norm(r); u = np.cross(r, f)
    return np.array([*pos, *f, *r, *u, math.tan(math.radians(fov) / 2), 0.0, 0.0, 0.0])




# ======================================================================= timeline (shots 4-6)
def sstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def sim_speed(f):
    # 1x real time until 420, ease-out to 0 at 434 (time remap to stillness), frozen afterwards
    if f <= 420:
        return 1.0
    if f >= 434:
        return 0.0
    u = (f - 420) / 14.0
    return (1 - u) ** 2


T_FREEZE = 3.7
_ts = {}


def sim_time(f):
    # integrate backwards from the freeze
    if f >= 434:
        return T_FREEZE
    acc = 0.0
    g = 434.0
    while g > f:
        acc += sim_speed(g - 0.5) / 24.0
        g -= 1.0
    return T_FREEZE - acc


WATER_AB = np.array([0.45, 0.075, 0.030])     # pure-ish pool water absorption, 1/m (red dies first)
NEUTRAL_AB = np.array([0.03, 0.01, 0.0])


def medium(f):
    """absorption (3), sig_s, sig_t (3). Water until 480; as n -> 1 the water 'disappears' and its colour with it;
    from 525 the new medium is neutral (colour is then born from dispersion only)."""
    if f < 480:
        w = 1.0
    elif f < 525:
        w = 1.0 - sstep(480, 522, f)
    else:
        w = 0.0
    ab = WATER_AB * w + NEUTRAL_AB * (1 - w)
    sig_s = float(os.environ.get('SIGS', '0.025')) * w + 0.13 * (1 - w)
    return ab, sig_s, ab + sig_s


def segment(f):
    return 0 if f < 300 else 1 if f < 360 else 2 if f < 390 else 3 if f < 405 else 4


def index_of(f):
    """(n_d, Abbe V). V=inf -> achromatic. n is kept >= 1.004 (n = 1 exactly is a singular, all-black case)."""
    nd, V = _index_of(f)
    return max(nd, 1.004), V


def _index_of(f):
    if f < 480:
        return 1.333, 1e9
    if f < 525:
        return 1.333 - 0.333 * sstep(480, 522, f), 1e9
    if f < 540:
        return 1.0 + 0.9 * sstep(525, 540, f) ** 0.8, 1e9
    # colour released on the downbeat: dispersion switches on within 2 frames
    nd = 1.9 + 0.52 * sstep(540, 575, f)
    VD = float(os.environ.get('VD', '7.0'))
    V = VD / max(1e-3, sstep(538, 540.5, f)) if f < 540.5 else VD * (1 - 0.3 * sstep(540, 569, f))
    return nd, V


CAM_C = ((1.3, 0.2, -DEPTH + 0.20), (1.50, 2.2, -DEPTH + 0.16), 56.0)


def glide_y(f):
    # forward glide for 405-569: 1.5 m/s, decelerating with the time remap to 0.06 m/s; y(540) = 0.2 (C frame)
    def v(g):
        if g < 420:
            return 1.5
        if g < 434:
            u = (g - 420) / 14.0
            return 0.06 + (1.5 - 0.06) * (1 - u) ** 2
        return 0.06
    y = 0.2; g = 540.0
    if f <= 540:
        while g > f:
            y -= v(g - 0.5) / 24; g -= 1
    else:
        while g < f:
            y += v(g + 0.5) / 24; g += 1
    return y


def camera(f):
    """returns pos, target, fov, exposure gain"""
    gain = 1.0
    if f < 300:   # 4a: from inside the white focus, back up the photon path, tilting to the horizon
        u = (f - 240) / 59.0
        sw = np.array([-0.12, -0.42, -0.90]); sw /= np.linalg.norm(sw)  # light propagation (approx. in water)
        start = np.array([0.9, 1.1, -DEPTH + 0.05])
        p = start - sw * (0.05 + 0.75 * u ** 1.3)
        up_look = np.array([0.0, 0.0, 1.0]); fwd = np.array([0.15, 1.0, 0.35]); fwd /= np.linalg.norm(fwd)
        a = sstep(0.0, 1.0, u)
        d = up_look * (1 - a) + fwd * a + np.array([0.0, 0.02, 0.0]); d /= np.linalg.norm(d)
        gain = (1.0 + 40.0 * math.exp(-(f - 240) / 2.5)) * (0.25 + 0.75 * a)
        return p, p + d, 64.0 - 8.0 * u, gain
    if f < 360:   # 4b: low lateral glide over the net
        u = (f - 300) / 60.0
        p = np.array([0.4 + 1.3 * u, 0.6, -DEPTH + 0.16])
        return p, p + np.array([1.0, 0.25, -0.30]), 54.0, gain
    if f < 390:   # 4c: top-down, fast diagonal track
        u = (f - 360) / 30.0
        p = np.array([1.6 + 0.9 * u, 1.4 + 0.5 * u, -0.25])
        return p, p + np.array([0.05, 0.12, -1.0]), 58.0, gain
    if f < 405:   # 4d: looking up through the shafts at the surface
        u = (f - 390) / 15.0
        p = np.array([2.2 + 0.6 * u, 0.4, -DEPTH + 0.25])
        return p, p + np.array([0.7, 0.3, 0.75]), 62.0, 0.35
    # 4e + 5 + 6: one continuous forward glide that ends on the approved C framing at 540
    pc, tc, fc = CAM_C
    y = glide_y(f) - 0.2
    p = np.array([pc[0], pc[1] + y, pc[2]])
    t = np.array([tc[0], tc[1] + y, tc[2]])
    return p, t, fc, gain


def render(f, out):
    t0 = time.time()
    nd, V = index_of(f)
    ts = sim_time(f)
    HF = oc.height(ts)
    tex = np.zeros((NT, NT, 3), np.float32); vol = np.zeros((NZ, NV, NV, 3), np.float32)
    if V > 1e6:
        nb_ = 1
        cw = [np.array([1.0, 0.82, 0.62])]; nls = [nd]
    else:
        B_c = (nd - 1) / V / 1.91; A_c = nd - B_c / 0.5876 ** 2
        nls = list(A_c + B_c / (lams * 1e6) ** 2); cw = [rgbw[b] for b in range(NB_)]; nb_ = NB_
    SUB = int(os.environ.get('SUB', '8'))
    ab, sig_s, sig_t = medium(f)
    if segment(f) in (0, 3):
        # looking up at the surface: the veil would wash out the Snell window -> clear water close to the camera
        sig_s = sig_s * 0.25; sig_t = ab + sig_s
    for b in range(nb_):
        photons(HF, L, float(nls[b]), SUN, DEPTH, NT, NV, NZ, SUB, b * 31 + 7 + (f * 1009 if nb_ == 1 else 0), tex, vol, np.asarray(cw[b], np.float64), ab)
    t1 = time.time()
    tex = ndimage.gaussian_filter(tex, (0.8, 0.8, 0), mode='wrap')
    NL = 5
    TEXM = np.stack([tex] + [ndimage.gaussian_filter(tex, (2 ** l * 0.7, 2 ** l * 0.7, 0), mode='wrap') for l in range(1, NL)])
    HFM = np.stack([HF] + [ndimage.gaussian_filter(HF, (2 ** l * 0.7, 2 ** l * 0.7, 0), mode='wrap') for l in range(1, NL)]).astype(np.float32)
    vol = ndimage.gaussian_filter(vol, (0.6, 1.0, 1.0, 0), mode='wrap')
    t2 = time.time()
    d = -SUN; eta = 1 / nd; cosi = -d[2]; k = 1 - eta * eta * (1 - cosi * cosi)
    sunw = eta * d + (eta * cosi - math.sqrt(k)) * np.array([0, 0, 1.0]); sunw = -sunw / np.linalg.norm(sunw)
    p, tg, fov, gain = camera(f)
    p2, _, _, _ = camera(f + 0.5) if False else (None, None, None, None)
    cam = make_cam(p, tg, fov)
    # 180-degree shutter: camera displacement over half a frame
    pa = camera(f - 0.25)[0] if f - 0.25 >= 240 else p
    pb = camera(f + 0.25)[0]
    if segment(f - 0.25) == segment(f + 0.25) and f - 0.25 >= 240:
        cam[13:16] = np.asarray(pb) - np.asarray(pa)
    img = np.zeros((H, W, 3), np.float32)
    view(cam, W, H, TEXM, vol, L, DEPTH, sunw, img, 5 + f, HFM, nd, sig_t, sig_s, np.asarray(SUN, np.float64))
    t3 = time.time()
    img *= gain
    ex = float(os.environ.get('EXP', '1.0'))
    disp = post.grade(post.bloom2(img, 1.3), exposure=ex, sat=1.12 if f >= 540 else float(os.environ.get('SATPRE', '0.75')), lift_teal=0.0, warm_hi=0.0)
    disp = post.grain(disp, f, 0.010)
    Image.fromarray((np.clip(disp, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
    m = float(disp.mean()); dk = float((disp.mean(-1) < 0.05).mean())
    if not np.isfinite(img).all() or m < 0.03 or m > 0.96:
        print(f'ALARM f{f} mean={m:.3f} finite={np.isfinite(img).all()}', flush=True)
    print(f'stats f{f} mean={m:.3f} dark<0.05={dk:.2f}', flush=True)
    print(f'f{f} t={ts:.3f} n={nd:.3f} V={V:.3g} bins={nb_} photons {t1-t0:.1f}s filt {t2-t1:.1f}s view {t3-t2:.1f}s -> {out}', flush=True)


if __name__ == '__main__':
    f0 = int(sys.argv[1]); f1 = int(sys.argv[2]); step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    outdir = os.environ.get('OUTDIR', '/workspace/films/ARI-11_free_2min/v5/frames')
    os.makedirs(outdir, exist_ok=True)
    for f in range(f0, f1 + 1, step):
        o = f'{outdir}/f{f:04d}.png'
        if os.path.exists(o) and not os.environ.get('FORCE'):
            continue
        render(f, o)
