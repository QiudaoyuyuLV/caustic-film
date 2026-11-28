"""Ripples in the tumbler after a drop: exact linear modes of a circular basin (Neumann wall), capillary-gravity dispersion
w^2 = (g k + sigma/rho k^3) tanh(k h), viscous + meniscus damping. Initial condition: Gaussian crater at the impact point."""
import numpy as np, math
from scipy import special
import os
R = float(os.environ.get('RIPR', '0.0335')); HW = float(os.environ.get('RIPH', str(0.072 - 0.009)))          # radius, water depth (env: porcelain bowl)
G_ = 9.81; SIG = 0.0728 / 998.0; NU = 1.0e-6
M, NN = 34, 30
X0 = float(os.environ.get('RIPX', '0.011')); Y0 = float(os.environ.get('RIPY', '-0.006'))    # impact point (off-centre -> asymmetric rays)
A0 = 0.0011; W0 = 0.0026                  # crater depth / radius (m)


class Ripple:
    def __init__(self, ng=384):
        self.ng = ng
        xs = np.linspace(-R, R, ng); self.xs = xs
        X, Y = np.meshgrid(xs, xs)          # [iy, ix]
        r = np.hypot(X, Y); th = np.arctan2(Y, X)
        self.mask = r <= R
        th0 = math.atan2(Y0, X0); r0 = math.hypot(X0, Y0)
        # quadrature for projection (polar)
        nr, nt = 400, 256
        rq = (np.arange(nr) + 0.5) / nr * R; tq = (np.arange(nt) + 0.5) / nt * 2 * np.pi
        RQ, TQ = np.meshgrid(rq, tq)
        xq = RQ * np.cos(TQ); yq = RQ * np.sin(TQ)
        h0 = -A0 * np.exp(-((xq - X0) ** 2 + (yq - Y0) ** 2) / (2 * W0 ** 2))
        h0 += A0 * 0.35 * np.exp(-((np.hypot(xq - X0, yq - Y0) - 2.2 * W0) ** 2) / (2 * (0.8 * W0) ** 2))   # raised rim
        h0 -= h0.mean()
        dA = RQ * (R / nr) * (2 * np.pi / nt)
        modes = []
        for m in range(M):
            zs = special.jnp_zeros(m, NN) if m > 0 else np.concatenate([[0.0], special.jnp_zeros(0, NN - 1)])
            for z in zs:
                if z == 0.0:
                    continue
                k = z / R
                for trig in ((np.cos, 0), (np.sin, 1)) if m > 0 else ((np.cos, 0),):
                    phiq = special.jv(m, k * RQ) * trig[0](m * TQ)
                    a = (h0 * phiq * dA).sum() / ((phiq ** 2) * dA).sum()
                    if abs(a) < 1e-9:
                        continue
                    w = math.sqrt((G_ * k + SIG * k ** 3) * math.tanh(k * HW))
                    gam = 2 * NU * k * k + 0.55 + 0.004 * w
                    modes.append((m, k, trig[1], a, w, gam))
        self.modes = modes
        B = np.zeros((len(modes), ng, ng), np.float32)
        for i, (m, k, tr, a, w, gam) in enumerate(modes):
            B[i] = (special.jv(m, k * r) * (np.cos(m * th) if tr == 0 else np.sin(m * th))) * self.mask
        self.B = B.reshape(len(modes), -1)
        self.a = np.array([md[3] for md in modes]); self.w = np.array([md[4] for md in modes]); self.g = np.array([md[5] for md in modes])

    def height(self, t):
        if t <= 0:
            return np.zeros((self.ng, self.ng), np.float32)
        c = (self.a * np.cos(self.w * t) * np.exp(-self.g * t)).astype(np.float32)
        return (c @ self.B).reshape(self.ng, self.ng)

    def slopes(self, t):
        h = self.height(t).astype(np.float64)
        dx = self.xs[1] - self.xs[0]
        gy, gx = np.gradient(h, dx)
        Gm = np.stack([gx, gy], -1)
        Gm[~self.mask] = 0
        return Gm, h


if __name__ == '__main__':
    import time
    t0 = time.time(); rp = Ripple(); print('modes', len(rp.modes), time.time() - t0)
    for t in (0.05, 0.2, 0.5, 1.0, 2.0, 3.0):
        Gm, h = rp.slopes(t); print(t, 'h rms %.2e max %.2e slope max %.3f rms %.4f' % (h[rp.mask].std(), abs(h).max(), np.abs(Gm).max(), Gm[rp.mask].std()))
