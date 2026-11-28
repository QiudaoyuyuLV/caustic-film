import numpy as np, scipy.fft as sfft

class OceanFFT:
    """Tessendorf linear ocean (Phillips spectrum, deep water w^2 = g k), periodic tile."""
    def __init__(self, N, L, wind=11.0, wind_dir=(0.25, 1.0), rms=0.8, seed=3, kmin_cut=0.0, kmax_cut=1e9):
        g = 9.81
        self.N, self.L = N, L
        k1 = 2 * np.pi * np.fft.fftfreq(N, L / N)
        KX, KZ = np.meshgrid(k1, k1)   # rows = z, cols = x
        k = np.sqrt(KX ** 2 + KZ ** 2); k[0, 0] = 1e-9
        w = np.array(wind_dir, float); w /= np.linalg.norm(w)
        Lw = wind ** 2 / g
        kd = (KX * w[0] + KZ * w[1]) / k
        Ph = np.exp(-1 / (k * Lw) ** 2) / k ** 4 * kd ** 2 * np.exp(-(k * 0.05) ** 2)
        Ph[kd < 0] *= 0.07
        Ph[(k < kmin_cut) | (k > kmax_cut)] = 0
        Ph[0, 0] = 0
        rng = np.random.default_rng(seed)
        self.h0 = (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)) * np.sqrt(Ph / 2)
        self.h0m = np.conj(np.roll(np.flip(self.h0), 1, axis=(0, 1)))
        self.omega = np.sqrt(g * k)
        self.KX, self.KZ = KX, KZ
        h = self.height(0.0)[..., 0]
        s = rms / (h.std() + 1e-12)
        self.h0 *= s; self.h0m *= s

    def height(self, t):
        e = np.exp(1j * self.omega * t)
        Hk = self.h0 * e + self.h0m * np.conj(e)
        out = np.empty((self.N, self.N, 3), np.float32)
        out[..., 0] = sfft.ifft2(Hk, workers=8).real * self.N * self.N / self.N ** 2 * self.N ** 2 / self.N ** 2
        out[..., 1] = sfft.ifft2(1j * self.KX * Hk, workers=8).real
        out[..., 2] = sfft.ifft2(1j * self.KZ * Hk, workers=8).real
        out[..., 0] = sfft.ifft2(Hk, workers=8).real
        return out
