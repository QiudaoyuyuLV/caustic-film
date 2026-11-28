"""CAUSTIC v7: Sunlit architectural water courtyard photon & OceanFFT height tracer (for L04, L05, L06).

Generates:
  - maps/water_height.npy         (512x512 float32 meters, tiled periodic over L=4.0m)
  - maps/court_caustic_mono.npy   (2048x2048 float32 HDR irradiance for L04/L05, subtle natural water dispersion V=55)
  - maps/court_caustic_disp.npy   (2048x2048 float32 HDR irradiance for L06, 32-wavelength diamond prismatic fire n=1.78, V=14)
"""
import os
import math
import time
import numpy as np
import numba as nb
import scipy.fft as sfft
from scipy import ndimage

MAPS_DIR = r"E:\ARI11_caustic\v7_rebuild\maps"

L_TILE = 4.0
NS = 512       # heightfield grid for Blender 3D water surface mesh + photon tracing
NT = 2048      # floor caustic irradiance resolution (2 mm/texel over 4 m tile)
DEPTH = 1.18   # courtyard water depth (m)
SUN = np.array([0.16, 0.44, 0.883], dtype=np.float64)
SUN /= np.linalg.norm(SUN)


class OceanFFT:
    """Tessendorf Phillips-spectrum periodic capillary/gravity wave heightfield."""
    def __init__(self, N, L, wind=0.85, wind_dir=(0.55, 1.0), rms=0.0095, seed=17, kmax_cut=105.0):
        g = 9.81
        self.N, self.L = N, L
        k1 = 2.0 * np.pi * np.fft.fftfreq(N, L / N)
        KX, KZ = np.meshgrid(k1, k1)
        k = np.sqrt(KX ** 2 + KZ ** 2)
        k[0, 0] = 1e-9
        w = np.array(wind_dir, dtype=np.float64)
        w /= np.linalg.norm(w)
        Lw = wind ** 2 / g
        kd = (KX * w[0] + KZ * w[1]) / k
        Ph = np.exp(-1.0 / (k * Lw) ** 2) / (k ** 4) * (kd ** 2) * np.exp(-(k * 0.045) ** 2)
        Ph[kd < 0] *= 0.08
        Ph[k > kmax_cut] = 0.0
        Ph[0, 0] = 0.0
        rng = np.random.default_rng(seed)
        self.h0 = (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)) * np.sqrt(Ph / 2.0)
        self.h0m = np.conj(np.roll(np.flip(self.h0), 1, axis=(0, 1)))
        self.omega = np.sqrt(g * k)
        self.KX, self.KZ = KX, KZ
        h0_spatial = self.height(0.0)[..., 0]
        scale = rms / (h0_spatial.std() + 1e-12)
        self.h0 *= scale
        self.h0m *= scale

    def height(self, t):
        e = np.exp(1j * self.omega * t)
        Hk = self.h0 * e + self.h0m * np.conj(e)
        out = np.empty((self.N, self.N, 3), dtype=np.float32)
        out[..., 0] = sfft.ifft2(Hk, workers=8).real
        out[..., 1] = sfft.ifft2(1j * self.KX * Hk, workers=8).real
        out[..., 2] = sfft.ifft2(1j * self.KZ * Hk, workers=8).real
        return out


def spectral_basis(nbins, nd_ref, abbe_v):
    lams = (np.arange(nbins) + 0.5) / nbins * 300e-9 + 400e-9
    l_nm = lams * 1e9

    def g(x, mu, s1, s2):
        return np.where(x < mu, np.exp(-0.5 * ((x - mu) / s1) ** 2), np.exp(-0.5 * ((x - mu) / s2) ** 2))

    X = 1.056 * g(l_nm, 599.8, 37.9, 31.0) + 0.362 * g(l_nm, 442.0, 16.0, 26.7) - 0.065 * g(l_nm, 501.1, 20.4, 26.2)
    Y = 0.821 * g(l_nm, 568.8, 46.9, 40.5) + 0.286 * g(l_nm, 530.9, 16.3, 31.1)
    Z = 1.217 * g(l_nm, 437.0, 11.8, 36.0) + 0.681 * g(l_nm, 459.0, 26.0, 13.8)
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.clip((M @ np.stack([X, Y, Z])).T, 0.0, None)
    rgb /= rgb.sum(axis=0, keepdims=True)
    B_c = (nd_ref - 1.0) / abbe_v / 1.91
    A_c = nd_ref - B_c / (0.5876 ** 2)
    nls = A_c + B_c / ((lams * 1e6) ** 2)
    return nls.astype(np.float64), rgb.astype(np.float64)


@nb.njit(parallel=True, fastmath=True, cache=False)
def trace_pool_floor(HF, L, n, sun, depth, NT, sub, seed, tex, cw):
    NSs = HF.shape[0]
    dx0 = -sun[0]
    dy0 = -sun[1]
    dz0 = -sun[2]
    M = NSs * sub
    pw = (1.0 / (sub * sub)) * (NT / NSs) ** 2 * (-dz0)
    for j in nb.prange(M):
        for i in range(M):
            hsh = (i * 73856093) ^ (j * 19349663) ^ (seed * 83492791)
            hsh = (hsh ^ (hsh >> 13)) * 1274126177
            hsh = hsh ^ (hsh >> 16)
            r1 = (hsh & 0xFFFF) / 65536.0
            r2 = ((hsh >> 16) & 0xFFFF) / 65536.0
            u = (i + r1) / sub
            v = (j + r2) / sub
            iu = int(u) % NSs
            iv = int(v) % NSs
            fu = u - int(u)
            fv = v - int(v)
            iu2 = (iu + 1) % NSs
            iv2 = (iv + 1) % NSs
            gx = (HF[iv, iu, 1] * (1.0 - fu) + HF[iv, iu2, 1] * fu) * (1.0 - fv) + (HF[iv2, iu, 1] * (1.0 - fu) + HF[iv2, iu2, 1] * fu) * fv
            gy = (HF[iv, iu, 2] * (1.0 - fu) + HF[iv, iu2, 2] * fu) * (1.0 - fv) + (HF[iv2, iu, 2] * (1.0 - fu) + HF[iv2, iu2, 2] * fu) * fv
            hh = (HF[iv, iu, 0] * (1.0 - fu) + HF[iv, iu2, 0] * fu) * (1.0 - fv) + (HF[iv2, iu, 0] * (1.0 - fu) + HF[iv2, iu2, 0] * fu) * fv
            nx = -gx
            ny = -gy
            nz = 1.0
            nl = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx /= nl; ny /= nl; nz /= nl
            x0 = u / NSs * L
            y0 = v / NSs * L
            cosi = -(dx0 * nx + dy0 * ny + dz0 * nz)
            eta = 1.0 / n
            k = 1.0 - eta * eta * (1.0 - cosi * cosi)
            if k <= 0.0:
                continue
            cost = math.sqrt(k)
            rs = (cosi - n * cost) / (cosi + n * cost)
            rp = (cost - n * cosi) / (cost + n * cosi)
            T = 1.0 - 0.5 * (rs * rs + rp * rp)
            tx = eta * dx0 + (eta * cosi - cost) * nx
            ty = eta * dy0 + (eta * cosi - cost) * ny
            tz = eta * dz0 + (eta * cosi - cost) * nz
            s = (depth + hh) / -tz
            fx = x0 + tx * s
            fy = y0 + ty * s
            ix = int(math.floor(fx / L * NT)) % NT
            iy = int(math.floor(fy / L * NT)) % NT
            e = pw * T
            tex[iy, ix, 0] += e * cw[0]
            tex[iy, ix, 1] += e * cw[1]
            tex[iy, ix, 2] += e * cw[2]


def generate_courtyard_maps():
    os.makedirs(MAPS_DIR, exist_ok=True)
    t0 = time.time()
    oc = OceanFFT(NS, L_TILE, wind=0.85, wind_dir=(0.55, 1.0), rms=0.0095, seed=17, kmax_cut=105.0)
    HF = oc.height(3.4)
    np.save(os.path.join(MAPS_DIR, "water_height.npy"), HF[..., 0].astype(np.float32))
    print(f"[water] heightfield {NS}x{NS} rms={HF[...,0].std()*1000:.2f}mm in {time.time()-t0:.1f}s")

    # 1) Natural clear sunlit water caustic (L04 / L05): 16 wavelengths with real water dispersion V=55
    t1 = time.time()
    tex_mono = np.zeros((NT, NT, 3), dtype=np.float32)
    nls_m, cws_m = spectral_basis(16, nd_ref=1.333, abbe_v=55.0)
    for b in range(16):
        trace_pool_floor(HF, L_TILE, float(nls_m[b]), SUN, DEPTH, NT, 6, 100 + b * 23, tex_mono, cws_m[b])
    tex_mono = ndimage.gaussian_filter(tex_mono, (0.85, 0.85, 0), mode="wrap").astype(np.float32)
    np.save(os.path.join(MAPS_DIR, "court_caustic_mono.npy"), tex_mono)
    print(f"[water] mono caustic in {time.time()-t1:.1f}s | max={tex_mono.max():.2f} p99={np.percentile(tex_mono,99):.2f}")

    # 2) Prismatic birth (L06): 32 continuous wavelengths (zero banding), diamond refraction n=1.78, V=14
    t2 = time.time()
    tex_disp = np.zeros((NT, NT, 3), dtype=np.float32)
    nls_d, cws_d = spectral_basis(32, nd_ref=1.78, abbe_v=14.0)
    for b in range(32):
        trace_pool_floor(HF, L_TILE, float(nls_d[b]), SUN, DEPTH, NT, 5, 500 + b * 41, tex_disp, cws_d[b])
    tex_disp = ndimage.gaussian_filter(tex_disp, (0.85, 0.85, 0), mode="wrap").astype(np.float32)
    np.save(os.path.join(MAPS_DIR, "court_caustic_disp.npy"), tex_disp)
    print(f"[water] disp caustic in {time.time()-t2:.1f}s | max={tex_disp.max():.2f} p99={np.percentile(tex_disp,99):.2f}")


if __name__ == "__main__":
    generate_courtyard_maps()
