"""Shot 1 (f0-59) and the rhyme frames: one fold-caustic line (spectral Airy, partially coherent) on dark oak, macro.
World-anchored version of frameA.py: the camera glides along the line at constant speed, the band breathes with a
distant slow wave, dust motes drift in 3D through the light sheet. Every frame is a pure function of f."""
import sys, os, numpy as np, math
from scipy.special import airy
from scipy import ndimage
sys.path.insert(0, '/workspace/films/ARI-11_free_2min/src2')
import post
from PIL import Image
W, H = 1440, 1080

w0 = 14e-6
BAND0 = 120e-6
xi = np.linspace(-400e-6, 2500e-6, 120001)
lams = np.linspace(400e-9, 700e-9, 31)
V = np.exp(-0.5 * ((lams - 555e-9) / 48e-9) ** 2); S = 1.0 + 1.2 * (lams - 400e-9) / 300e-9
wts = V * S; wts /= wts.sum()
prof = np.zeros_like(xi)
for lam, wt in zip(lams, wts):
    w = w0 * (lam / 550e-9) ** (2 / 3)
    a = airy(-xi / w)[0]
    prof += wt * a * a / w * w0
dxg = xi[1] - xi[0]
prof = ndimage.uniform_filter1d(prof, max(1, int(0.35 * w0 / dxg)))
prof /= prof.max()

th = math.radians(26.0)
dist = 0.030
FW = 3.0e-3
tanh_ = FW / 2 / dist
SINGLE = int(os.environ.get('SINGLE', '1'))
COCK = float(os.environ.get('COCK', '60'))
AMB1 = float(os.environ.get('AMB1', '0.035'))
SPEED = 2.4e-3 / 60          # m per frame along the line (constant motion)

# world-anchored oak albedo texture, 2 um texels (= ~1 screen px at focus)
TX0, TX1, TY0, TY1 = -4.0e-3, 4.0e-3, -3.0e-3, 9.0e-3
TD = 2.0e-6
rng = np.random.default_rng(7)
NTX = int((TX1 - TX0) / TD); NTY = int((TY1 - TY0) / TD)
fx = ndimage.gaussian_filter(rng.standard_normal((NTY, NTX)).astype(np.float32), (40, 1.2))
fy = ndimage.gaussian_filter(rng.standard_normal((NTY, NTX)).astype(np.float32), (160, 8))
pores = ndimage.gaussian_filter((ndimage.gaussian_filter(rng.random((NTY, NTX)).astype(np.float32), (8, 1.5)) > 0.535) * 1.0, 1.0)
ALB = 0.17 * (1 + 0.14 * fx / fx.std() + 0.12 * fy / fy.std()) * (1 - 0.35 * pores)
ALB = np.clip(ALB, 0.02, 0.4).astype(np.float32)
del fx, fy, pores
# 180-degree shutter: the table slides SPEED/2 per exposure along +Y -> box blur along texture rows
ALB_MB = ndimage.uniform_filter1d(ALB, max(1, int(SPEED * 0.5 / TD)), axis=0)

# dust motes: 3D positions (m) in the air above the line, slow drift
rm = np.random.default_rng(42)
NM = 90
_my = rm.uniform(-2e-3, 10e-3, NM)
MP = np.stack([-0.0003 + 0.07 * _my - 6 * _my ** 2 + rm.normal(0.35e-3, 0.7e-3, NM), _my, rm.uniform(0.15e-3, 7e-3, NM) ** 1.0], 1)
MV = rm.normal(0, 1.0e-6, (NM, 3)); MV[:, 2] += 0.6e-6
MLUM = (rm.pareto(1.8, NM) + 1) * 0.08


def bilinear(T, u, v):
    u = np.clip(u, 0, T.shape[1] - 1.001); v = np.clip(v, 0, T.shape[0] - 1.001)
    iu = u.astype(np.int32); iv = v.astype(np.int32); fu = u - iu; fv = v - iv
    return (T[iv, iu] * (1 - fu) + T[iv, iu + 1] * fu) * (1 - fv) + (T[iv + 1, iu] * (1 - fu) + T[iv + 1, iu + 1] * fu) * fv


def render(f, out, slide=None, breathe=True, seed_f=None):
    tsec = f / 24.0
    y0 = SPEED * f if slide is None else slide
    cam_pos = np.array([0.0, -dist * math.cos(th) + y0, dist * math.sin(th)])
    fwd = np.array([0.0, math.cos(th), -math.sin(th)]); r = np.array([1.0, 0, 0]); u = np.cross(r, fwd)
    py, px = np.mgrid[0:H, 0:W].astype(np.float64)
    sx = (2 * (px + 0.5) / W - 1) * tanh_; sy = (1 - 2 * (py + 0.5) / H) * tanh_ * H / W
    d = fwd[None, None, :] + sx[..., None] * r + sy[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    t = -cam_pos[2] / d[..., 2]
    X = cam_pos[0] + d[..., 0] * t; Y = cam_pos[1] + d[..., 1] * t
    band = BAND0 * (1 + (0.07 * math.sin(2 * math.pi * tsec / 2.5) if breathe else 0.0))
    xl = -0.00030 + 0.07 * Y - 6.0 * Y * Y
    q = (X - xl) / np.sqrt(1 + (0.07 - 12 * Y) ** 2) + band * 0.5
    if SINGLE:
        # one fold: dark side (evanescent Airy tail) | the line | the lit side, whose irradiance falls as 1/sqrt(distance)
        I = np.interp(-(q - band * 0.5) + 0.0, xi, prof, left=0.0, right=float(prof[-2000:].mean()))
    else:
        I = np.interp(q, xi, prof, left=0.0, right=0.0) * (q < band * 0.5) + np.interp(band - q, xi, prof, left=0.0, right=0.0) * (q >= band * 0.5)
    I = I * 0.75 * (1 + (0.04 * math.sin(2 * math.pi * tsec / 2.5 + 0.7) if breathe else 0.0))
    alb = bilinear(ALB_MB, (X - TX0) / TD, (Y - TY0) / TD)
    sunc = np.array([1.0, 0.80, 0.58])
    L = (alb * (I * float(os.environ.get('IK', '6.5')) + AMB1))[..., None] * sunc
    L += (np.roll(ndimage.gaussian_filter(I, 3), -6, axis=0) * 0.03)[..., None] * sunc
    coc = np.abs(1 / t - 1 / dist) * dist * COCK
    levels = [0, 1.5, 4, 8, 14, 24]
    blurs = [L if s == 0 else ndimage.gaussian_filter(L, (s, s, 0)) for s in levels]
    c = np.clip(coc, 0, levels[-1]); res = np.zeros_like(L)
    for i in range(len(levels) - 1):
        a, b = levels[i], levels[i + 1]
        m = ((c >= a) & (c <= b))[..., None]; fr = ((c - a) / (b - a))[..., None]
        res = np.where(m, blurs[i] * (1 - fr) + blurs[i + 1] * fr, res)
    # motes: project, thin-lens CoC
    P = MP + MV * f
    rel = P - cam_pos
    zc = rel @ fwd
    ok = zc > 2e-3
    sxp = (rel @ r) / zc / tanh_; syp = (rel @ u) / zc / (tanh_ * H / W)
    mx = (sxp + 1) * 0.5 * W; my = (1 - syp) * 0.5 * H
    rad = np.abs(1 / zc - 1 / dist) * dist * COCK * 1.0 + 1.2
    yy, xx = np.mgrid[0:H, 0:W]
    for k in np.nonzero(ok)[0]:
        x0, y0_, rr, lu = mx[k], my[k], min(rad[k], 90.0), MLUM[k]
        # only motes inside the light sheet above the line glow (|x - line| small in world)
        dxl = P[k, 0] - (-0.0003 + 0.07 * P[k, 1] - 6 * P[k, 1] ** 2)
        sheet = (1.0 if dxl < 0 else math.exp(-(dxl / 0.15e-3) ** 2)) if SINGLE else math.exp(-(dxl / 1.6e-3) ** 2)
        if sheet < 0.02:
            continue
        R = int(rr + 4); x0i, y0i = int(x0), int(y0_)
        a, b = max(0, y0i - R), min(H, y0i + R); c0, d0 = max(0, x0i - R), min(W, x0i + R)
        if a >= b or c0 >= d0:
            continue
        dd = np.sqrt((xx[a:b, c0:d0] - x0) ** 2 + (yy[a:b, c0:d0] - y0_) ** 2)
        disc = 1 / (1 + np.exp((dd - rr) / 0.8)) * (1 + 0.3 * np.clip(dd / rr, 0, 1) ** 6)
        disc /= max(1.0, np.pi * rr * rr) / 60.0
        res[a:b, c0:d0] += (disc * lu * sheet)[..., None] * sunc
    rr2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (W / 2) ** 2
    res *= (1 / (1 + 0.35 * rr2) ** 2)[..., None]
    lin = res.astype(np.float32)
    disp = post.grade(post.bloom2(lin, 1.4), exposure=1.0, sat=0.95, lift_teal=0.01, warm_hi=0.02)
    disp = post.grain(disp, f if seed_f is None else seed_f, 0.012)
    Image.fromarray((np.clip(disp, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
    return lin


if __name__ == '__main__':
    f0, f1 = int(sys.argv[1]), int(sys.argv[2])
    outdir = os.environ.get('OUTDIR', '/workspace/films/ARI-11_free_2min/v5/frames')
    os.makedirs(outdir, exist_ok=True)
    for f in range(f0, f1 + 1):
        o = f'{outdir}/f{f:04d}.png'
        if os.path.exists(o) and not os.environ.get('FORCE'):
            continue
        render(f, o); print('ok', o, flush=True)
