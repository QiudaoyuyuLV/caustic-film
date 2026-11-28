"""Importance-sampled fine photon maps of the wall for the S8 push. Reuses jewel.py's glass slabs and optics bit-for-bit.
Stage 1: uniform photons -> which emission cells (0.25 mm) ever land in each level window.  Stage 2: per level, emit only from those
(dilated) cells with weight cell_area/N.  Same physics as jewel.py trace(), just aimed.  usage: s8_build_fine.py OUT.npz [levels]"""
import sys, os, math, time, json
import numpy as np, numba as nb
sys.argv_save = sys.argv
src2 = os.environ.get('SRC2', r'E:\ARI11_caustic\src2'); sys.path.insert(0, src2)
# pull the geometry/optics definitions from jewel.py (everything above __main__), with the same env as S8
here = os.path.dirname(os.path.abspath(__file__))
jtxt = open(os.path.join(here, 'v5', 'src', 'jewel.py'), encoding='utf-8').read()
jtxt = jtxt.replace("sys.path.insert(0, '/workspace/films/ARI-11_free_2min/src2')", f'sys.path.insert(0, {src2!r})')
jtxt = jtxt.split("if __name__ == '__main__':")[0]
OUTNPZ = sys.argv[1]
G = {'__name__': 'jewel_defs', '__file__': os.path.join(here, 'v5', 'src', 'jewel.py'), 'sys': sys}
sys.argv = ['jewel.py', '625', 'x.png']
exec(compile(jtxt, 'jewel_defs', 'exec'), G)
sys.argv = sys.argv_save
BLK = G['BLK']; SUN = G['SUN']; N_GLASS = G['N_GLASS']; BUMP = G['BUMP']; WALLY = G['WALLY']; DIRK = G['DIRK']
face_normal = G['face_normal']; box_hit = G['box_hit']
WU = 0.72; HV = 0.34; CS = 0.00025; NA = int(round(WU / CS)); NB = int(round(HV / CS))
cx = 0.0; cy = -0.42; cz = 0.08

# levels: name, x0,x1,z0,z1 (mm), texel (um), mean raw hits per texel wanted
LEVELS = [
    (0, 20, 260, 20, 210, 100.0),
    (1, 140, 262, 70, 170, 50.0),
    (2, 205, 257, 95, 145, 20.0),
    (3, 223.2, 239.2, 111.6, 127.6, 6.0),
]
PH_PER_TEXEL = float(os.environ.get('S8_PHPT', '200'))
N1 = float(os.environ.get('S8_N1', '1e9'))
MAXN = float(os.environ.get('S8_MAXN', '4e9'))
DIL = int(os.environ.get('S8_DIL', '2'))


@nb.njit(inline='always', fastmath=True)
def one_path(a, bb, dx0, dy0, dz0, ux, uy, vx, vy, vz, BLK, n_g, bump, wally, dirk):
    """returns (hit, X, Z, wr, wg, wb) for a wall hit, same logic as jewel.trace (table hits are not wall hits)"""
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
                wr = dirk; wg = dirk; wb = dirk
                if dirk <= 0:
                    return False, 0.0, 0.0, 0.0, 0.0, 0.0
            if tt_tab < tt_wal:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
            X = ox + dx * tt_wal; Z = oz + dz * tt_wal
            return True, X, Z, wr, wg, wb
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
    return False, 0.0, 0.0, 0.0, 0.0, 0.0


@nb.njit(parallel=True, fastmath=True, cache=False)
def stage1(N, seed, nth, sun, BLK, n_g, bump, wally, dirk, win, flags):
    dx0 = -sun[0]; dy0 = -sun[1]; dz0 = -sun[2]
    ux = -dy0; uy = dx0; ul = math.sqrt(ux * ux + uy * uy); ux /= ul; uy /= ul
    vx = -dz0 * uy; vy = dz0 * ux; vz = dx0 * uy - dy0 * ux
    per = N // nth
    for th in nb.prange(nth):
        np.random.seed(seed * 7919 + th)
        for i in range(per):
            r1 = np.random.random(); r2 = np.random.random()
            a = (r1 - 0.5) * WU; bb = (r2 - 0.5) * HV
            hit, X, Z, wr, wg, wb = one_path(a, bb, dx0, dy0, dz0, ux, uy, vx, vy, vz, BLK, n_g, bump, wally, dirk)
            if hit:
                ia = int(r1 * WU / CS); ib = int(r2 * HV / CS)
                for k in range(win.shape[0]):
                    if X >= win[k, 0] and X < win[k, 1] and Z >= win[k, 2] and Z < win[k, 3]:
                        flags[th, ia, ib] |= (1 << k)


@nb.njit(parallel=True, fastmath=True, cache=False)
def stage2(N, seed, nth, sun, BLK, n_g, bump, wally, dirk, cia, cib, x0, z0, t, nx, nz, buf, hits):
    dx0 = -sun[0]; dy0 = -sun[1]; dz0 = -sun[2]
    ux = -dy0; uy = dx0; ul = math.sqrt(ux * ux + uy * uy); ux /= ul; uy /= ul
    vx = -dz0 * uy; vy = dz0 * ux; vz = dx0 * uy - dy0 * ux
    per = N // nth
    nc = cia.shape[0]
    for th in nb.prange(nth):
        np.random.seed(seed * 7919 + th)
        h = 0
        for i in range(per):
            c = int(np.random.random() * nc)
            if c >= nc:
                c = nc - 1
            a = (cia[c] + np.random.random()) * CS - WU * 0.5
            bb = (cib[c] + np.random.random()) * CS - HV * 0.5
            hit, X, Z, wr, wg, wb = one_path(a, bb, dx0, dy0, dz0, ux, uy, vx, vy, vz, BLK, n_g, bump, wally, dirk)
            if hit:
                ix = int((X - x0) / t); iz = int((Z - z0) / t)
                if ix >= 0 and ix < nx and iz >= 0 and iz < nz:
                    buf[th, iz, ix, 0] += wr; buf[th, iz, ix, 1] += wg; buf[th, iz, ix, 2] += wb
                    h += 1
        hits[th] += h


if __name__ == '__main__':
    from scipy import ndimage
    nth = nb.get_num_threads()
    sel = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else [l[0] for l in LEVELS]
    t0 = time.time()
    win = np.array([[l[1] * 1e-3, l[2] * 1e-3, l[3] * 1e-3, l[4] * 1e-3] for l in LEVELS], np.float64)
    mpath = OUTNPZ + '.mask.npy'
    if os.path.exists(mpath):
        allflags = np.load(mpath); print('loaded mask', mpath, flush=True)
    else:
        allflags = np.zeros((NA, NB), np.uint8)
        done = 0; chunk = int(2.5e8); seed = 1
        while done < N1:
            flags = np.zeros((nth, NA, NB), np.uint8)
            stage1(chunk, seed, nth, SUN, BLK, N_GLASS, BUMP, WALLY, DIRK, win, flags)
            allflags |= np.bitwise_or.reduce(flags, axis=0); done += chunk; seed += 1
            print(f'stage1 {done:.2e} photons {time.time()-t0:.0f}s cells/level', [int(((allflags >> k) & 1).sum()) for k in range(len(LEVELS))], flush=True)
        np.save(mpath, allflags)
    out = {}
    for (k, xa, xb, za, zb, tum) in LEVELS:
        if k not in sel: continue
        t = tum * 1e-6; x0 = xa * 1e-3; z0 = za * 1e-3
        nx = int(round((xb - xa) * 1e-3 / t)); nz = int(round((zb - za) * 1e-3 / t))
        m = ((allflags >> k) & 1).astype(bool)
        m = ndimage.binary_dilation(m, iterations=DIL)
        cia, cib = np.nonzero(m); cia = cia.astype(np.int32); cib = cib.astype(np.int32)
        Am = len(cia) * CS * CS
        print(f'level {k}: texel {tum}um grid {nx}x{nz}  emission cells {len(cia)} ({100*len(cia)/(NA*NB):.4f}% of plane) area {Am*1e6:.1f} mm2', flush=True)
        tot = np.zeros((nz, nx, 3), np.float64); N = 0; hits_all = 0; seed = 100 + k * 1000
        target = PH_PER_TEXEL * nx * nz; ck = int(2e7) * nth // 8 // nth * nth
        t1 = time.time()
        while hits_all < target and N < MAXN:
            buf = np.zeros((nth, nz, nx, 3), np.float32); hits = np.zeros(nth, np.int64)
            stage2(ck, seed, nth, SUN, BLK, N_GLASS, BUMP, WALLY, DIRK, cia, cib, x0, z0, t, nx, nz, buf, hits)
            tot += buf.sum(0); N += ck; hits_all += int(hits.sum()); seed += 1; del buf
            print(f'  L{k} N={N:.2e} hits={hits_all:.3e}/{target:.3e} ({100*hits_all/target:.0f}%) {time.time()-t1:.0f}s', flush=True)
        m_ = (tot * (Am / N) / (t * t)).astype(np.float32)
        m_ = ndimage.gaussian_filter(m_, (1.0, 1.0, 0))
        out[f'm{k}'] = m_; out[f'lv{k}'] = np.array([x0, z0, t, nx, nz], np.float64)
        out[f'meta{k}'] = np.array([N, hits_all, Am, len(cia)], np.float64)
        print(f'  L{k} done: mean irradiance {float(m_.mean()):.4f} max {float(m_.max()):.3f}  traced {N:.2e}', flush=True)
        np.savez(OUTNPZ.replace('.npz', f'_L{k}.npz'), **{kk: v for kk, v in out.items() if kk.endswith(str(k))})
    np.savez(OUTNPZ, **out)
    print('saved', OUTNPZ, f'{time.time()-t0:.0f}s', flush=True)
