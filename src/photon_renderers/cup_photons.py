"""Photon tracer for the glossy white porcelain cup (shots 2, 3, 9, 10 v6).
Interior = cone wall r(z) = A + Bs (z - ZB), flat bottom at ZB, water/tea up to ZW (optional ripple slope grid G).
Sun light enters over the rim; every interaction is exact Fresnel: glaze (n=1.50) specular reflection from air or from
water, water surface refraction/reflection (TIR included). The un-reflected part at the glaze is deposited as
irradiance on the porcelain (wall map u=angle, v=z; bottom map x,y). Units: normal sun irradiance = 1.
Blender renders these maps as exitant radiance on the inner surface (sun light-linked off the inner surface)."""
import math, sys, time, numpy as np, numba as nb

import os
ZB = 0.007; ZR = float(os.environ.get("CUPZR", "0.074")); A = float(os.environ.get("CUPA", "0.036")); BS = float(os.environ.get("CUPBS", "0.02"))   # inner geometry (m); env -> never numba-cache
ZW = 0.052                                           # liquid level
NGL = 1.50; NW = 1.333
RB = A                                               # bottom radius
TDB = 0.0001                                         # bottom texel (m)
NUW = 2400; TDZ = 0.0001                             # wall map: angle bins, z texel


@nb.njit(inline='always', fastmath=True)
def fres(ci, n1, n2):
    s2 = (n1 / n2) ** 2 * (1 - ci * ci)
    if s2 >= 1.0:
        return 1.0, 0.0
    ct = math.sqrt(1 - s2)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct); rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    return 0.5 * (rs * rs + rp * rp), ct


@nb.njit(inline='always', fastmath=True)
def cone_hit(ox, oy, oz, dx, dy, dz):
    # (x^2 + y^2) = (A + BS (z - ZB))^2, smallest t > 1e-7 with ZB <= z <= ZR
    k0 = A - BS * ZB
    a = dx * dx + dy * dy - BS * BS * dz * dz
    rz = k0 + BS * oz
    b = 2 * (ox * dx + oy * dy - BS * dz * rz)
    c = ox * ox + oy * oy - rz * rz
    best = 1e30
    if abs(a) < 1e-14:
        if abs(b) > 1e-14:
            t = -c / b
            if t > 2e-6:
                best = t
    else:
        disc = b * b - 4 * a * c
        if disc >= 0:
            sq = math.sqrt(disc)
            for t in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)):
                if t > 2e-6 and t < best:
                    z = oz + dz * t
                    if ZB <= z <= ZR and (k0 + BS * z) > 0:
                        best = t
    if best < 1e30:
        z = oz + dz * best
        if z < ZB or z > ZR:
            return 1e30
    return best


@nb.njit(parallel=True, fastmath=True)
def trace(N, sun, seed, nth, bot, wal, sur, G, GR, tea, zw, haswater, nodirect):
    dx0 = -sun[0]; dy0 = -sun[1]; dz0 = -sun[2]
    RR = A + BS * (ZR - ZB)
    area = math.pi * RR * RR
    per = N // nth
    pw = area * (-dz0) / (per * nth)
    NB = bot.shape[1]; NZ = wal.shape[1]; NU = wal.shape[2]
    NGg = G.shape[0]
    for th in nb.prange(nth):
        np.random.seed(seed * 7919 + th)
        for i in range(per):
            rr = RR * math.sqrt(np.random.random()); aa = 2 * math.pi * np.random.random()
            ox = rr * math.cos(aa); oy = rr * math.sin(aa); oz = ZR
            dx = dx0; dy = dy0; dz = dz0
            w = 1.0
            inw = False; path_w = 0.0
            for ev in range(10):
                if w < 1e-4:
                    break
                tc = cone_hit(ox, oy, oz, dx, dy, dz)
                tw_ = 1e30
                if haswater:
                    if (not inw) and dz < 0 and oz > zw:
                        tw_ = (zw - oz) / dz
                    elif inw and dz > 0:
                        tw_ = (zw - oz) / dz
                tb = 1e30
                if dz < 0:
                    tb = (ZB - oz) / dz
                tt = min(tc, tw_, tb)
                if tt > 1e29:
                    break          # leaves through the opening
                px = ox + dx * tt; py = oy + dy * tt; pz = oz + dz * tt
                if inw:
                    path_w += tt
                if tt == tb:
                    if px * px + py * py <= RB * RB:
                        ix = int((px + RB) / TDB); iy = int((py + RB) / TDB)
                        if 0 <= ix < NB and 0 <= iy < NB and not (nodirect and ev == 0):
                            if inw:
                                bot[th, iy, ix, 0] += pw * w * math.exp(-tea[0] * path_w)
                                bot[th, iy, ix, 1] += pw * w * math.exp(-tea[1] * path_w)
                                bot[th, iy, ix, 2] += pw * w * math.exp(-tea[2] * path_w)
                            else:
                                bot[th, iy, ix, 0] += pw * w; bot[th, iy, ix, 1] += pw * w; bot[th, iy, ix, 2] += pw * w
                    break
                if tt == tw_:
                    # liquid surface (optionally rippled)
                    nx = 0.0; ny = 0.0; nz = 1.0
                    if NGg > 1:
                        gu = (px + GR) / (2 * GR) * (NGg - 1); gv = (py + GR) / (2 * GR) * (NGg - 1)
                        if 0 <= gu < NGg - 1 and 0 <= gv < NGg - 1:
                            iu = int(gu); iv = int(gv); fu = gu - iu; fv = gv - iv
                            sx = (G[iv, iu, 0] * (1 - fu) + G[iv, iu + 1, 0] * fu) * (1 - fv) + (G[iv + 1, iu, 0] * (1 - fu) + G[iv + 1, iu + 1, 0] * fu) * fv
                            sy = (G[iv, iu, 1] * (1 - fu) + G[iv, iu + 1, 1] * fu) * (1 - fv) + (G[iv + 1, iu, 1] * (1 - fu) + G[iv + 1, iu + 1, 1] * fu) * fv
                            nx = -sx; ny = -sy; nl = math.sqrt(nx * nx + ny * ny + 1.0); nx /= nl; ny /= nl; nz = 1.0 / nl
                    ci = -(dx * nx + dy * ny + dz * nz)
                    if ci < 0:
                        nx = -nx; ny = -ny; nz = -nz; ci = -ci
                    n1 = NW if inw else 1.0; n2 = 1.0 if inw else NW
                    R, ct = fres(ci, n1, n2)
                    if not inw:
                        jx = int((px + RB * 1.3) / TDB / 1.3); jy = int((py + RB * 1.3) / TDB / 1.3)
                        if 0 <= jx < NB and 0 <= jy < NB:
                            sur[th, jy, jx] += pw * w
                    if inw and R >= 1.0:
                        dx += 2 * ci * nx; dy += 2 * ci * ny; dz += 2 * ci * nz
                    elif inw:
                        # leaves upward through the surface: keep the reflected part
                        w *= R
                        dx += 2 * ci * nx; dy += 2 * ci * ny; dz += 2 * ci * nz
                    else:
                        w *= (1 - R)
                        eta = n1 / n2
                        dx = eta * dx + (eta * ci - ct) * nx; dy = eta * dy + (eta * ci - ct) * ny; dz = eta * dz + (eta * ci - ct) * nz
                        inw = True
                    l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
                    ox = px + dx * 1e-6; oy = py + dy * 1e-6; oz = pz + dz * 1e-6
                    continue
                # glaze wall
                rr_ = math.sqrt(px * px + py * py) + 1e-12
                # inward normal of the cone: -(x, y)/r + BS z-component, normalised
                nx = -px / rr_; ny = -py / rr_; nz = BS
                nl = math.sqrt(nx * nx + ny * ny + nz * nz); nx /= nl; ny /= nl; nz /= nl
                ci = -(dx * nx + dy * ny + dz * nz)
                if ci < 0:
                    nx = -nx; ny = -ny; nz = -nz; ci = -ci
                R, ct = fres(ci, NW if inw else 1.0, NGL)
                ang = math.atan2(py, px)
                iu = int((ang + math.pi) / (2 * math.pi) * NU) % NU; iz = int((pz - ZB) / TDZ)
                if 0 <= iz < NZ and not (nodirect and ev == 0):
                    dep = pw * w * (1 - R)
                    if inw:
                        wal[th, iz, iu, 0] += dep * math.exp(-tea[0] * path_w); wal[th, iz, iu, 1] += dep * math.exp(-tea[1] * path_w); wal[th, iz, iu, 2] += dep * math.exp(-tea[2] * path_w)
                    else:
                        wal[th, iz, iu, 0] += dep; wal[th, iz, iu, 1] += dep; wal[th, iz, iu, 2] += dep
                w *= R
                dx += 2 * ci * nx; dy += 2 * ci * ny; dz += 2 * ci * nz
                l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
                ox = px + dx * 1e-6; oy = py + dy * 1e-6; oz = pz + dz * 1e-6


def run(N, elev, azim, tea=(0.0, 0.0, 0.0), zw=ZW, water=True, G=None, GR=0.0, seed=1, nodirect=False):
    e = math.radians(elev); a = math.radians(azim)
    sun = np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])
    nth = 8
    NB = int(2 * RB / TDB); NZ = int((ZR - ZB) / TDZ)
    bot = np.zeros((nth, NB, NB, 3), np.float32); wal = np.zeros((nth, NZ, NUW, 3), np.float32); sur = np.zeros((nth, NB, NB), np.float32)
    if G is None:
        G = np.zeros((1, 1, 2))
    chunk = int(2e8); nch = max(1, int(math.ceil(N / chunk)))
    t0 = time.time()
    for c in range(nch):
        trace(chunk, sun, seed * 1000 + c, nth, bot, wal, sur, G, GR, np.asarray(tea, np.float64), zw, water, nodirect)
        print('chunk', c, f'{time.time() - t0:.1f}s', flush=True)
    bot = bot.sum(0) / nch / (TDB * TDB)
    z = ZB + (np.arange(NZ) + 0.5) * TDZ; rz = A + BS * (z - ZB)
    cell = (2 * math.pi * rz / NUW)[:, None] * TDZ * math.sqrt(1 + BS * BS)
    wal = wal.sum(0) / nch / cell[..., None]
    sur = sur.sum(0) / nch / (TDB * 1.3) ** 2
    run.sur = sur
    return bot, wal


if __name__ == '__main__':
    from PIL import Image
    N = int(float(sys.argv[1])); out = sys.argv[2]
    for el in [float(v) for v in sys.argv[3].split(',')]:
        bot, wal = run(N, el, 0.0, tea=(3.0, 9.0, 25.0))
        np.savez(f'{out}_e{int(el)}.npz', bot=bot, wal=wal)
        b = bot[..., 1]; t = b / max(1e-9, np.percentile(b[b > 0], 99.5))
        Image.fromarray(np.flipud((np.clip(t, 0, 1) ** 0.5 * 255).astype(np.uint8))).save(f'{out}_e{int(el)}_bot.png')
        ww = wal[..., 1]; t = ww / max(1e-9, np.percentile(ww[ww > 0], 99.5))
        Image.fromarray(np.flipud((np.clip(t, 0, 1) ** 0.5 * 255).astype(np.uint8))).resize((1200, 590)).save(f'{out}_e{int(el)}_wal.png')
        print('el', el, 'bot max', bot.max(), 'mean', bot.mean(), 'wal max', wal.max())


def save_maps(bot, wal, prefix, maps=16.0, blur=1.2):
    """16-bit RGB PNGs for Blender (row 0 = top -> flipped so v=0 is z=ZB / y=-RB)."""
    import cv2
    from scipy import ndimage
    b = ndimage.gaussian_filter(bot, (blur, blur, 0)); w = ndimage.gaussian_filter(wal, (blur, blur, 0), mode=('nearest', 'wrap', 'nearest'))
    for arr, nm in ((b, '_bot.png'), (w, '_wall.png')):
        a = np.clip(np.flipud(arr) / maps, 0, 1) * 65535
        cv2.imwrite(prefix + nm, a[..., ::-1].astype(np.uint16))
    print('saved', prefix, 'bot max', bot.max(), 'wall max', wal.max())
