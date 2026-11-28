"""Post-processing, title overlay, QA stats, and Look-dev contact sheet builder for CAUSTIC v7."""
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


FONT_SERIF_SC = r"C:\Windows\Fonts\NotoSerifSC-VF.ttf"
FONT_SANS_SC = r"C:\Windows\Fonts\NotoSansSC-VF.ttf"


def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / max(1e-9, b - a)))
    return t * t * (3.0 - 2.0 * t)


def load_png_float(path):
    """Load 8-bit or 16-bit PNG into float32 [0, 1]. Uses cv2/OpenCV if available, else PIL."""
    try:
        import cv2
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is not None:
            if arr.dtype == np.uint16:
                f = arr.astype(np.float32) / 65535.0
            else:
                f = arr.astype(np.float32) / 255.0
            if f.ndim == 3 and f.shape[2] >= 3:
                f = f[..., :3][..., ::-1]
            return f
    except Exception:
        pass
    im = Image.open(path).convert("RGB")
    return np.asarray(im, dtype=np.float32) / 255.0


def save_16bit_png(path, img_float):
    """Save [0, 1] float32 array as 16-bit RGB PNG (falls back to 8-bit PNG only if no 16-bit writer)."""
    arr = np.clip(img_float, 0.0, 1.0)
    # TPDF dither tiny amount before quantizing
    try:
        import cv2
        u16 = np.clip(arr[..., ::-1] * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        cv2.imwrite(path, u16)
        return
    except Exception:
        pass
    # Pure Python PNG 16-bit writer via zlib + struct
    import struct, zlib
    h, w, _ = arr.shape
    u16 = np.clip(arr * 65535.0 + 0.5, 0, 65535).astype(">u2")
    raw_rows = b"".join(b"\x00" + u16[y].tobytes() for y in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def apply_subtle_bloom(img, thresh=0.72, strength=0.14, sigmas=(4.0, 14.0, 36.0)):
    """Subtle optical halation on high-luminance highlights only; preserves darks and midtones."""
    lum = img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722
    mask = np.maximum(0.0, lum - thresh) / max(1e-6, 1.0 - thresh)
    hi = img * mask[..., None]
    glow = np.zeros_like(img)
    wts = [0.50, 0.32, 0.18]
    for s, w in zip(sigmas, wts):
        glow += ndimage.gaussian_filter(hi, (s, s, 0)) * w
    return np.clip(img + glow * strength, 0.0, 1.0)


def overlay_title_s10(img_float, alpha=1.0, y_frac=0.76):
    """Overlay crisp Noto Serif SC title '焦散 / C A U S T I C' with soft shadow."""
    if alpha <= 0:
        return img_float
    h, w, _ = img_float.shape
    mask_im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(mask_im)
    font_path = FONT_SERIF_SC if os.path.exists(FONT_SERIF_SC) else FONT_SANS_SC
    f1 = ImageFont.truetype(font_path, 90)
    f2 = ImageFont.truetype(font_path, 28)
    t1 = "焦散"
    t2 = "C A U S T I C"
    w1 = dr.textlength(t1, font=f1)
    w2 = dr.textlength(t2, font=f2)
    y0 = int(h * y_frac)
    dr.text(((w - w1) / 2.0, y0), t1, font=f1, fill=255)
    dr.text(((w - w2) / 2.0, y0 + 114), t2, font=f2, fill=255)

    m = np.asarray(mask_im, dtype=np.float32)[..., None] / 255.0 * alpha * 0.92
    sh = ndimage.gaussian_filter(np.asarray(mask_im, dtype=np.float32) / 255.0, 10.0)[..., None] * alpha * 0.62
    out = img_float * (1.0 - sh)
    text_col = np.array([1.0, 0.96, 0.88], dtype=np.float32)
    return np.clip(out * (1.0 - m) + m * text_col, 0.0, 1.0)


def check_still_stats(path):
    arr = load_png_float(path)
    h, w, c = arr.shape
    lum = arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722
    finite = bool(np.isfinite(arr).all())
    stats = {
        "file": os.path.basename(path),
        "size": f"{w}x{h}",
        "finite": finite,
        "mean": round(float(lum.mean()), 4),
        "p05": round(float(np.percentile(lum, 5)), 4),
        "p50": round(float(np.percentile(lum, 50)), 4),
        "p95": round(float(np.percentile(lum, 95)), 4),
        "p99": round(float(np.percentile(lum, 99)), 4),
        "dark_lt_03": round(float((lum < 0.03).mean()), 4),
        "clip_gt_98": round(float((lum > 0.98).mean()), 4),
    }
    return stats


def make_contact_sheet(lookdev_dir, out_jpg):
    """Build 5x2 labeled contact sheet of L01..L10 for unified visual audit."""
    labels = [
        ("L01_opening_fold.png", "L01 · Opening Fold (Airy)"),
        ("L02_one_bowl.png", "L02 · One Bowl (Cusp Heart)"),
        ("L03_ripple_swallowtail.png", "L03 · Ripple (Swallowtail)"),
        ("L04_water_courtyard.png", "L04 · Water Courtyard"),
        ("L05_snells_window.png", "L05 · Snell's Window"),
        ("L06_prismatic_birth.png", "L06 · Prismatic Dispersion"),
        ("L07_cast_glass_chapel.png", "L07 · Cast-Glass Chapel"),
        ("L08_airy_push.png", "L08 · Airy Deep Push"),
        ("L09_two_bowls_meet.png", "L09 · Two Bowls Meet"),
        ("L10_drop_and_title.png", "L10 · Water Drop & Title"),
    ]
    cols, rows = 5, 2
    tw, th = 540, 405
    pad = 16
    cap_h = 30
    cw = cols * tw + (cols + 1) * pad
    ch = rows * (th + cap_h) + (rows + 1) * pad + 44
    canvas = Image.new("RGB", (cw, ch), (18, 19, 21))
    dr = ImageDraw.Draw(canvas)
    font_path = FONT_SANS_SC if os.path.exists(FONT_SANS_SC) else FONT_SERIF_SC
    ft_title = ImageFont.truetype(font_path, 22)
    ft_cap = ImageFont.truetype(font_path, 15)
    dr.text((pad, 12), "CAUSTIC v7 · Architectural Natural Light Look-Dev Board (1440x1080 -> 5x2)", font=ft_title, fill=(235, 232, 224))

    for idx, (fname, title) in enumerate(labels):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = 44 + pad + r * (th + cap_h + pad)
        fpath = os.path.join(lookdev_dir, fname)
        if os.path.exists(fpath):
            arr = load_png_float(fpath)
            u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
            tile = Image.fromarray(u8).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x, y))
        else:
            dr.rectangle([x, y, x + tw, y + th], fill=(35, 35, 38), outline=(90, 50, 50))
            dr.text((x + 12, y + th // 2 - 8), f"MISSING: {fname}", font=ft_cap, fill=(220, 120, 120))
        dr.text((x + 2, y + th + 6), title, font=ft_cap, fill=(205, 202, 195))

    canvas.save(out_jpg, quality=95)
    return out_jpg


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "qa"
    lookdev_dir = r"E:\ARI11_caustic\v7_rebuild\lookdev"
    if mode == "l10":
        raw_p = os.path.join(lookdev_dir, "_L10_raw.png")
        out_p = os.path.join(lookdev_dir, "L10_drop_and_title.png")
        arr = load_png_float(raw_p)
        arr = apply_subtle_bloom(arr, thresh=0.70, strength=0.14)
        arr = overlay_title_s10(arr, alpha=1.0, y_frac=0.76)
        save_16bit_png(out_p, arr)
        os.remove(raw_p)
        print("L10 post done ->", out_p)
    elif mode == "qa":
        for fn in sorted(os.listdir(lookdev_dir)):
            if fn.endswith(".png") and not fn.startswith("_"):
                print(check_still_stats(os.path.join(lookdev_dir, fn)))
        sheet = make_contact_sheet(lookdev_dir, os.path.join(lookdev_dir, "contact_sheet_v7_lookdev.jpg"))
        print("contact_sheet:", sheet)
