"""ARI-11 CAUSTIC assembly: 720 frames -> v5/assembly/frames/fXXXX.png (+ validation report).
Sources: box PNGs in frames_final (S1, pool S4-S6, S7, S8); Mark1 EXRs in m1final/ (S2, S3, S9, S10) graded here."""
import os, sys, math, json
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import numpy as np, cv2
sys.path.insert(0, '/workspace/films/ARI-11_free_2min/src2')
import post
from PIL import Image, ImageDraw, ImageFont
V5 = '/workspace/films/ARI-11_free_2min/v5'
FF = V5 + '/frames_final'; M1 = V5 + '/m1final'; OUT = V5 + '/assembly/frames'
os.makedirs(OUT, exist_ok=True)
W, H = 1440, 1080


def ss(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)


def readexr(p):
    import OpenEXR
    return OpenEXR.File(p).channels()['RGBA'].pixels[..., :3].astype(np.float32)


def blackpoint_for(f):
    """macro frames: print the heart down like a darkroom print (black point on the GI floor), easing out as the camera pulls back."""
    if 60 <= f <= 149:
        return BP_MACRO * (1 - ss(90, 116, f))
    if 210 <= f <= 239:
        return BP_MACRO * ss(212, 226, f)
    if 645 <= f <= 679:
        return BP9
    return 0.0


BP_MACRO = float(os.environ.get('BPM', '0.0050'))
EM = float(os.environ.get('EM', '35'))
BP9 = float(os.environ.get('BP9', '0.003'))
E9 = float(os.environ.get('E9', '5.5'))


def exposure_for(f):
    if 60 <= f <= 149:
        return math.exp(math.log(EM) + (math.log(3.5) - math.log(EM)) * ss(88, 112, f))
    if 150 <= f <= 239:
        e = math.exp(math.log(3.5) + (math.log(EM) - math.log(3.5)) * ss(214, 230, f))
        if f >= 210:                      # push into the cusp: the focus burns to white (cut on white to the pool net at 240)
            e *= 1 + 6 * ss(228, 239, f) ** 2
        return e
    if 645 <= f <= 679: return E9 * (1 + 0.22 * math.exp(-((f - 661) / 6.0) ** 2))   # the meeting: both hearts at their brightest
    if 680 <= f <= 719: return 1.4
    return 1.0


def grade_exr(f):
    x = readexr(f'{M1}/f{f:04d}.exr')
    if x.shape[1] != W:
        x = cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)
    bp = blackpoint_for(f)
    if bp > 0:
        c = np.median(x[::8, ::8].reshape(-1, 3), 0); c = c / max(1e-9, c.mean())   # subtract a black of the floor's own hue
        x = np.maximum(x - bp * c, 0.0)
    d = post.grade(post.bloom2(x, 1.2), exposure=exposure_for(f), sat=0.95 - 0.25 * min(1.0, bp / 0.004), lift_teal=0.015 * (1 - min(1.0, bp / 0.004)), warm_hi=0.02)
    if 226 <= f <= 239:                   # burning in: the light blooms (hides the photon-map grain that the push exposes)
        kb = ss(226, 236, f); d = d * (1 - kb) + cv2.GaussianBlur(d, (0, 0), 6 + 30 * kb) * kb
    if 230 <= f <= 239:                   # the last frames go fully white
        k = ss(230, 239, f); d = d * (1 - k) + k
    return post.grain(d, f, 0.010)


POOLDIR = os.environ.get('POOLDIR', V5 + '/frames_pool1440')


def png(p):
    im = Image.open(p).convert('RGB')
    if im.size != (W, H):                 # half-res pool frames (stale RES=0.5 in the render shell) -> Lanczos up until the 1440 re-render lands
        im = im.resize((W, H), Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'


def title(d, f):
    a = ss(690, 702, f) * (1 - ss(712, 719, f) * 0.0)
    if a <= 0: return d
    im = Image.new('L', (W, H), 0); dr = ImageDraw.Draw(im)
    f1 = ImageFont.truetype(FONT, 92, index=2); f2 = ImageFont.truetype(FONT, 30, index=2)
    t1 = '焦散'; t2 = 'C A U S T I C'
    w1 = dr.textlength(t1, font=f1); w2 = dr.textlength(t2, font=f2)
    dr.text(((W - w1) / 2, H * 0.78), t1, font=f1, fill=255)
    dr.text(((W - w2) / 2, H * 0.78 + 118), t2, font=f2, fill=255)
    m = np.asarray(im).astype(np.float32)[..., None] / 255 * a * 0.92
    sh = cv2.GaussianBlur(np.asarray(im).astype(np.float32) / 255, (0, 0), 9)[..., None] * a * 0.55
    d = d * (1 - sh)
    return d * (1 - m) + m * np.array([1.0, 0.95, 0.86])


def frame(f):
    if 60 <= f <= 239 or 645 <= f <= 719:
        d = grade_exr(f)
    else:
        src = f'{FF}/f{f:04d}.png'
        if 240 <= f <= 569 and os.path.exists(f'{POOLDIR}/f{f:04d}.png'):
            src = f'{POOLDIR}/f{f:04d}.png'
        d = png(src)
        if 622 <= f <= 644:               # S8: the wall fold dissolves into shot 1's Airy line (teal -> gold rhyme)
            if f <= 634:                  # the wall photon map runs out of resolution in the deep push: local-contrast 'clarity' keeps the fold legible
                c = 0.9 * ss(621, 627, f)
                bl = cv2.GaussianBlur(d, (0, 0), 18)
                d = np.clip(d + c * (d - bl), 0, 1)
            k = ss(631, 644, f)               # timing frozen to events_locked.csv (dissolve 631–644)
            d = d * (1 - k) + png(f'{FF}/f0000.png') * k
    if f >= 694:                          # end: the picture sinks toward black under the title (sound tail continues)
        d = d * (1 - ss(694, 719, f) * 0.88)
    if f >= 680:
        d = title(d, f)
    return np.clip(d, 0, 1)


if __name__ == '__main__':
    f0, f1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 719)
    rep = []
    for f in range(f0, f1 + 1):
        d = frame(f)
        Image.fromarray((d * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/f{f:04d}.png')
        y = d @ np.array([0.2126, 0.7152, 0.0722])
        rep.append(dict(f=f, mean=float(y.mean()), dark=float((y < 0.03).mean()), clip=float((y > 0.98).mean())))
        print(f, rep[-1], flush=True)
    json.dump(rep, open(f'{V5}/assembly/stats_{f0}_{f1}.json', 'w'))
