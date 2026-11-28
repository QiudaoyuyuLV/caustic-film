"""QA for the assembled ARI-11 frames + EXR NaN check + contact sheet + per-shot colour table."""
import os, glob, json, numpy as np
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
from PIL import Image
V5 = '/workspace/films/ARI-11_free_2min/v5'; A = V5 + '/assembly'
SH = [('S1', 0, 59), ('S2', 60, 149), ('S3', 150, 239), ('S4', 240, 419), ('S5', 420, 479), ('S6', 480, 569), ('S7', 570, 614), ('S8', 615, 644), ('S9', 645, 679), ('S10', 680, 719)]
fs = sorted(glob.glob(A + '/frames/f*.png')); rep = dict(n_frames=len(fs), missing=[], bad=[], black=[], mostly_black=[], jumps=[], exr_nan=[])
prev = None; per = {}
for f in range(720):
    p = f'{A}/frames/f{f:04d}.png'
    if not os.path.exists(p): rep['missing'].append(f); prev = None; continue
    try:
        im = Image.open(p); a = np.asarray(im.convert('RGB')).astype(np.float32) / 255
        if im.size != (1440, 1080): rep['bad'].append([f, 'size', im.size])
    except Exception as e:
        rep['bad'].append([f, str(e)]); prev = None; continue
    y = a @ np.array([0.2126, 0.7152, 0.0722])
    if y.mean() < 0.02: rep['black'].append(f)
    if (y < 0.03).mean() > 0.9: rep['mostly_black'].append(f)
    sm = a[::4, ::4]
    if prev is not None:
        d = float(np.abs(sm - prev).mean())
        if d > 0.12: rep['jumps'].append([f, round(d, 3)])
    prev = sm
    s = [n for n, a0, a1 in SH if a0 <= f <= a1][0]
    per.setdefault(s, []).append(a.reshape(-1, 3).mean(0))
rep['shot_mean_rgb'] = {k: [round(float(x), 3) for x in np.mean(v, 0)] for k, v in per.items()}
import OpenEXR
for p in sorted(glob.glob(V5 + '/m1final/f*.exr')):
    x = OpenEXR.File(p).channels()['RGBA'].pixels
    if not np.isfinite(x).all(): rep['exr_nan'].append(os.path.basename(p))
rep['n_exr'] = len(glob.glob(V5 + '/m1final/f*.exr'))
json.dump(rep, open(A + '/qa_report.json', 'w'), indent=1)
print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 30 else f'{len(v)} items') for k, v in rep.items()}, indent=1))
# contact sheet: every 15th frame (48 tiles), 8 x 6
tw, th = 300, 225; S = Image.new('RGB', (8 * tw, 6 * th))
for i, f in enumerate(range(0, 720, 15)):
    p = f'{A}/frames/f{f:04d}.png'
    if os.path.exists(p):
        S.paste(Image.open(p).convert('RGB').resize((tw, th)), ((i % 8) * tw, (i // 8) * th))
S.save(A + '/contact_sheet_every15.jpg', quality=90)
