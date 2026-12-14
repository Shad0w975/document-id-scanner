"""Generate a synthetic test set with exact ground-truth corners.

Each sample is a flat page or ID card rendered on a procedural surface (wood,
cloth, tiles, desk ...) and seen by a pinhole camera from a random 3D pose, then
degraded with uneven light, a soft shadow, colour cast, blur, noise and JPEG
compression. Because the pose is known, the true corner positions, the true
aspect ratio and the flat page are all available for evaluation.

    python tools/make_synthetic.py --out data/synthetic --n 40 --seed 7
"""

import argparse
import json
import os
import textwrap

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", "/Library/Fonts"]


def _font(size, bold=False, serif=False):
    names = []
    if serif:
        names += ["DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf", "timesbd.ttf" if bold else "times.ttf"]
    names += ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "arialbd.ttf" if bold else "arial.ttf"]
    for d in FONT_DIRS:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


PARAGRAPHS = [
    "A camera maps the three-dimensional world onto a two-dimensional sensor. When a flat "
    "object such as a sheet of paper is photographed at an angle, the mapping between the "
    "paper and the image is a homography: a 3x3 matrix that can be estimated from four "
    "point correspondences.",
    "Edges are places where the image intensity changes quickly. The Canny detector smooths "
    "the image, computes the gradient, keeps only local maxima along the gradient direction "
    "and links them with two thresholds (hysteresis).",
    "Adaptive thresholding compares every pixel with the mean of its own neighbourhood "
    "instead of a single global value. This keeps text readable even when one half of the "
    "page is in shadow and the other half is in bright light.",
    "The Hough transform lets every edge pixel vote for all the lines that pass through it. "
    "Peaks in the accumulator are lines that many pixels agree on, which makes the method "
    "robust to gaps and to missing parts of a contour.",
    "Before measuring anything in an image, check the units. Pixel coordinates grow to the "
    "right and downwards, while most mathematics assumes the y axis points up.",
    "Inverse warping visits every pixel of the output and asks where it came from in the "
    "input. Sampling the input with bilinear or bicubic interpolation avoids holes that "
    "forward mapping would leave behind.",
]


def render_page(rng, w=1240, h=1754):
    paper = tuple(int(v) for v in rng.integers(238, 256, 3))
    img = Image.new("RGB", (w, h), paper)
    d = ImageDraw.Draw(img)
    m = 110
    serif = bool(rng.integers(0, 2))
    title = rng.choice(["Lecture Notes - Image Formation", "Homework 3: Geometric Vision",
                        "Lab Report - Edge Detection", "Study Sheet: Feature Matching",
                        "Meeting Minutes - Project Planning"])
    d.text((m, m), title, fill=(20, 20, 20), font=_font(46, True, serif))
    d.line((m, m + 70, w - m, m + 70), fill=(40, 40, 40), width=3)
    y = m + 110
    body = _font(26, False, serif)
    paras = list(PARAGRAPHS)
    rng.shuffle(paras)
    for k, p in enumerate(paras[:4]):
        if k == 2 and rng.random() < 0.6:          # a small table
            cols = ["Method", "Corners", "Time (ms)"]
            rows = [["Contours", "4/4", "12"], ["Hough lines", "4/4", "19"], ["Manual", "4/4", "-"]]
            cw = (w - 2 * m) // 3
            for r, row in enumerate([cols] + rows):
                for c, cell in enumerate(row):
                    x0, y0 = m + c * cw, y + r * 48
                    d.rectangle((x0, y0, x0 + cw, y0 + 48), outline=(60, 60, 60), width=2)
                    d.text((x0 + 14, y0 + 10), cell, fill=(20, 20, 20),
                           font=_font(24, r == 0, serif))
            y += 4 * 48 + 40
        for line in textwrap.wrap(p, 70):
            d.text((m, y), line, fill=(25, 25, 25), font=body)
            y += 38
        y += 26
        if k == 1 and rng.random() < 0.6:          # a simple figure
            d.rectangle((m, y, m + 420, y + 260), outline=(50, 50, 50), width=3)
            pts = [(m + 20 + 38 * i, y + 230 - int(180 * (1 - np.exp(-i / 3)))) for i in range(11)]
            d.line(pts, fill=(30, 60, 160), width=4)
            d.text((m + 440, y + 110), "Figure 1: response curve", fill=(40, 40, 40), font=_font(22, False, serif))
            y += 300
    d.text((w // 2 - 20, h - m + 20), str(int(rng.integers(1, 30))), fill=(60, 60, 60), font=body)
    return np.array(img)[:, :, ::-1].copy()


def render_card(rng, w=1011, h=638):
    base = np.array(rng.choice([[235, 225, 205], [210, 228, 240], [225, 240, 225], [245, 235, 240]]))
    img = Image.new("RGB", (w, h), tuple(int(v) for v in base[::-1]))
    d = ImageDraw.Draw(img)
    band = tuple(int(v) for v in rng.choice([[30, 60, 140], [120, 30, 40], [20, 100, 80], [60, 60, 60]]))
    d.rectangle((0, 0, w, 130), fill=band)
    d.text((40, 35), "SAMPLE IDENTITY CARD", fill=(255, 255, 255), font=_font(48, True))
    # photo box with a simple silhouette
    d.rectangle((50, 170, 310, 500), fill=(200, 200, 205), outline=(90, 90, 90), width=3)
    d.ellipse((125, 210, 235, 330), fill=(140, 140, 150))
    d.ellipse((85, 340, 275, 560), fill=(140, 140, 150))
    d.rectangle((50, 500, 310, 560), fill=tuple(int(v) for v in base[::-1]))
    f, fb = _font(30), _font(30, True)
    fields = [("Name", "Sample Student"), ("ID No.", str(int(rng.integers(100000, 999999)))),
              ("Faculty", "Engineering"), ("Valid to", f"{int(rng.integers(1, 13)):02d}/20{int(rng.integers(27, 31))}")]
    for i, (k, v) in enumerate(fields):
        d.text((350, 180 + i * 70), k + ":", fill=(60, 60, 60), font=f)
        d.text((520, 180 + i * 70), v, fill=(10, 10, 10), font=fb)
    x = 350
    while x < w - 50:                                # barcode-like strip
        bw = int(rng.integers(2, 7))
        d.rectangle((x, 500, x + bw, 580), fill=(15, 15, 15))
        x += bw + int(rng.integers(2, 6))
    return np.array(img)[:, :, ::-1].copy()


def background(rng, w, h):
    kind = rng.choice(["wood", "cloth", "tiles", "desk", "stripes"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3)
    if kind == "wood":
        warp = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 40) * 400
        rings = 0.5 + 0.5 * np.sin((yy + warp) / rng.uniform(9, 20))
        c1 = np.array(rng.choice([[40, 75, 120], [30, 55, 95], [70, 110, 150]]), np.float32)
        img = c1[None, None, :] * (0.75 + 0.35 * rings[..., None]) + 6 * noise[..., None]
    elif kind == "cloth":
        c = np.array(rng.uniform(40, 200, 3), np.float32)
        weave = 0.5 + 0.5 * np.sin(xx * 1.3) * np.sin(yy * 1.3)
        img = c[None, None, :] * (0.85 + 0.15 * weave[..., None]) + 10 * noise[..., None]
    elif kind == "tiles":
        c = np.array(rng.uniform(90, 200, 3), np.float32)
        s = rng.integers(120, 260)
        grout = ((xx % s) < 6) | ((yy % s) < 6)
        img = np.where(grout[..., None], c * 0.55, c) + 8 * noise[..., None]
    elif kind == "desk":
        c = np.array(rng.uniform(20, 120, 3), np.float32)
        img = c[None, None, :] * (0.8 + 0.4 * (xx / w)[..., None]) + 5 * noise[..., None]
    else:  # stripes (like a table cloth)
        c1 = np.array(rng.uniform(120, 230, 3), np.float32)
        c2 = np.array(rng.uniform(20, 120, 3), np.float32)
        s = rng.integers(40, 90)
        ang = rng.uniform(0, np.pi)
        t = (xx * np.cos(ang) + yy * np.sin(ang)) % s
        img = np.where((t < s * 0.25)[..., None], c2, c1) + 6 * noise[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    # a couple of distractor objects (pen, phone, mug) lying on the surface
    for _ in range(int(rng.integers(0, 3))):
        col = tuple(int(v) for v in rng.uniform(10, 230, 3))
        if rng.random() < 0.5:
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            L, T, a = rng.uniform(150, 350), rng.uniform(10, 22), rng.uniform(0, 180)
            box = cv2.boxPoints(((cx, cy), (L, T), a)).astype(np.int32)
            cv2.fillPoly(img, [box], col, cv2.LINE_AA)
        else:
            cv2.circle(img, (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                       int(rng.uniform(60, 120)), col, -1, cv2.LINE_AA)
    return img, kind


def rotation(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def project_document(rng, doc_w_mm, doc_h_mm, W, H):
    """Random camera pose; returns image corners (TL TR BR BL) and focal length."""
    for _ in range(200):
        f = rng.uniform(0.8, 1.3) * max(W, H)
        R = rotation(rng.uniform(-35, 35), rng.uniform(-35, 35), rng.uniform(-20, 20))
        obj = np.array([[-doc_w_mm / 2, -doc_h_mm / 2, 0], [doc_w_mm / 2, -doc_h_mm / 2, 0],
                        [doc_w_mm / 2, doc_h_mm / 2, 0], [-doc_w_mm / 2, doc_h_mm / 2, 0]])
        cover = rng.uniform(0.25, 0.7)               # fraction of the frame area
        Z = f * np.sqrt(doc_w_mm * doc_h_mm / (cover * W * H))
        t = np.array([rng.uniform(-0.12, 0.12) * Z * W / f, rng.uniform(-0.12, 0.12) * Z * H / f, Z])
        P = (R @ obj.T).T + t
        if (P[:, 2] <= 0).any():
            continue
        uv = np.stack([f * P[:, 0] / P[:, 2] + W / 2, f * P[:, 1] / P[:, 2] + H / 2], 1)
        m = 0.03 * min(W, H)
        if (uv[:, 0] > m).all() and (uv[:, 0] < W - m).all() and (uv[:, 1] > m).all() and (uv[:, 1] < H - m).all():
            return uv.astype(np.float32), float(f)
    raise RuntimeError("could not place document")


def degrade(rng, img):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    grad = (xx * np.cos(a) + yy * np.sin(a)) / max(w, h)
    light = rng.uniform(0.75, 1.0) + rng.uniform(0.0, 0.35) * (grad - grad.mean())
    out = img.astype(np.float32) * light[..., None]
    if rng.random() < 0.6:                            # soft shadow (a hand / phone)
        mask = np.zeros((h, w), np.float32)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        pts = np.array([[cx + rng.uniform(-1, 1) * w * 0.4, cy + rng.uniform(-1, 1) * h * 0.4] for _ in range(5)])
        cv2.fillPoly(mask, [cv2.convexHull(pts.astype(np.int32))], 1.0)
        mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(15, 45))
        out *= (1 - rng.uniform(0.2, 0.45) * mask)[..., None]
    gains = np.array([rng.uniform(0.85, 1.08), 1.0, rng.uniform(0.9, 1.12)], np.float32)  # B G R
    out *= gains[None, None, :]
    s = rng.uniform(0.0, 1.2)
    if s > 0.3:
        out = cv2.GaussianBlur(out, (0, 0), s)
    out += rng.normal(0, rng.uniform(1.5, 5), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    q = int(rng.integers(70, 93))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def make_sample(rng, idx, out_dir):
    is_card = idx % 10 >= 7                         # 30 % ID cards
    if is_card:
        flat, (wmm, hmm) = render_card(rng), (85.6, 53.98)
        W, H = 1280, 960
    else:
        flat, (wmm, hmm) = render_page(rng), (210.0, 297.0)
        W, H = (960, 1280) if rng.random() < 0.7 else (1280, 960)
    bg, kind = background(rng, W, H)
    uv, f = project_document(rng, wmm, hmm, W, H)
    fh, fw = flat.shape[:2]
    src = np.float32([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]])
    Hm = cv2.getPerspectiveTransform(src, uv)
    # supersample the edge so the page border is anti-aliased like a real photo
    warped = cv2.warpPerspective(flat, Hm, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((fh, fw), 255, np.uint8), Hm, (W, H), flags=cv2.INTER_LINEAR)
    m = (mask.astype(np.float32) / 255.0)[..., None]
    photo = (warped * m + bg * (1 - m)).astype(np.uint8)
    photo = degrade(rng, photo)
    name = f"{idx:03d}_{'card' if is_card else 'page'}"
    cv2.imwrite(os.path.join(out_dir, name + ".jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
    small = cv2.resize(flat, (fw // 2, fh // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out_dir, "gt", name + ".png"), small)
    return {"file": name + ".jpg", "flat": "gt/" + name + ".png", "type": "id" if is_card else "a4",
            "corners": uv.round(2).tolist(), "aspect_w_over_h": wmm / hmm,
            "focal_px": round(f, 1), "background": str(kind)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "gt"), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    meta = [make_sample(rng, i, a.out) for i in range(a.n)]
    with open(os.path.join(a.out, "ground_truth.json"), "w") as fp:
        json.dump(meta, fp, indent=1)
    print(f"wrote {len(meta)} samples to {a.out}")


if __name__ == "__main__":
    main()
