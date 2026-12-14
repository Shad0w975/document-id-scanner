"""Corner ordering, aspect-ratio estimation and perspective rectification."""

import numpy as np
import cv2

# Known physical aspect ratios (long side / short side)
PAPER_RATIOS = {
    "a4": 297.0 / 210.0,       # ISO 216 paper (A3, A4, A5 ... all share it)
    "letter": 11.0 / 8.5,      # US letter
    "id": 85.60 / 53.98,       # ISO/IEC 7810 ID-1 (ID cards, bank cards)
}


def order_corners(pts):
    """Return the 4 points ordered as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                      # clockwise in image coords
    start = np.argmin(pts.sum(axis=1))              # top-left has the smallest x + y
    return np.roll(pts, -start, axis=0)


def quad_area(q):
    q = np.asarray(q, dtype=np.float64).reshape(4, 2)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def is_convex(q):
    q = np.asarray(q, dtype=np.float64).reshape(4, 2)
    signs = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(np.sign(cross))
    return all(s == signs[0] and s != 0 for s in signs)


def side_lengths(q):
    tl, tr, br, bl = order_corners(q)
    top = np.linalg.norm(tr - tl)
    bottom = np.linalg.norm(br - bl)
    left = np.linalg.norm(bl - tl)
    right = np.linalg.norm(br - tr)
    return top, right, bottom, left


def estimate_aspect_ratio(quad, image_shape):
    """Estimate the real width/height ratio of a rectangle seen in perspective.

    Uses the single-view rectangle method (Zhang & He, "Whiteboard scanning and
    image enhancement", 2007): the four corners of a rectangle give enough
    constraints to recover the focal length (principal point assumed at the image
    centre) and from it the true aspect ratio. When the view is almost
    fronto-parallel the focal length is not observable, so the ratio falls back to
    the mean side lengths.

    Returns (width / height, focal_length or None).
    """
    tl, tr, br, bl = order_corners(quad).astype(np.float64)
    h, w = image_shape[:2]
    u0, v0 = w / 2.0, h / 2.0

    # Zhang's notation: m1 = TL, m2 = TR, m3 = BL, m4 = BR (centred, homogeneous)
    m1, m2, m3, m4 = [np.array([p[0] - u0, p[1] - v0, 1.0]) for p in (tl, tr, bl, br)]

    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1

    top, right, bottom, left = side_lengths(quad)
    simple = ((top + bottom) / 2.0) / max((left + right) / 2.0, 1e-6)
    if not (np.all(np.isfinite(n2)) and np.all(np.isfinite(n3))):
        return simple, None

    # Near fronto-parallel views make the focal length badly conditioned (a
    # fraction of a pixel of corner noise can flip its sign). In that case, or
    # when the estimate is outside the range of real phone / webcam lenses
    # (about 0.55x to 2x the long image side in pixels), a typical phone focal
    # length is used instead; the aspect ratio barely depends on f in those views.
    long_side = float(max(w, h))
    f_est = None
    denom = n2[2] * n3[2]
    if abs(denom) > 1e-12:
        f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / denom
        if np.isfinite(f2) and f2 > 0:
            f_est = float(np.sqrt(f2))
    if f_est is not None and 0.55 * long_side <= f_est <= 2.0 * long_side:
        f, used = f_est, f_est
    else:
        f, used = 0.9 * long_side, None
    f2 = f * f

    a2 = (n2[0] ** 2 + n2[1] ** 2) / f2 + n2[2] ** 2
    a3 = (n3[0] ** 2 + n3[1] ** 2) / f2 + n3[2] ** 2
    ratio = np.sqrt(a2 / a3) if a3 > 0 else np.nan
    if not np.isfinite(ratio) or ratio <= 0:
        return simple, None
    return float(ratio), used


def classify_document(ratio, tolerance=0.06):
    """Snap a measured aspect ratio to a known document type if it is close."""
    long_short = max(ratio, 1.0 / ratio)
    best, best_err = "free", tolerance
    for name, r in PAPER_RATIOS.items():
        err = abs(long_short - r) / r
        if err < best_err:
            best, best_err = name, err
    return best


def output_size(quad, image_shape, doc_type="auto", long_side=None):
    """Choose the output (width, height) of the flattened scan.

    The scale keeps roughly the resolution the document had in the photo; the
    proportions come from the estimated aspect ratio, snapped to A4 / letter / ID-1
    when the measurement is close to one of them.
    """
    ratio, _ = estimate_aspect_ratio(quad, image_shape)
    kind = classify_document(ratio) if doc_type == "auto" else doc_type
    if kind in PAPER_RATIOS:
        r = PAPER_RATIOS[kind]
        ratio = r if ratio >= 1 else 1.0 / r

    top, right, bottom, left = side_lengths(quad)
    if long_side is None:
        long_side = max(top, right, bottom, left)
        if kind == "id":
            long_side = max(long_side, 1011)        # 85.6 mm at 300 dpi
        elif kind in ("a4", "letter"):
            long_side = max(long_side, 1754)        # A4 at 150 dpi: smoother text after thresholding
        long_side = int(np.clip(long_side, 400, 3508))  # 3508 px = A4 long side at 300 dpi
    if ratio >= 1:
        w, h = long_side, long_side / ratio
    else:
        w, h = long_side * ratio, long_side
    return int(round(w)), int(round(h)), kind


def rectify(image, quad, doc_type="auto", long_side=None):
    """Warp the quadrilateral region of `image` to a flat, fronto-parallel image."""
    tl, tr, br, bl = order_corners(quad)
    w, h, kind = output_size(quad, image.shape, doc_type, long_side)
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, H, kind
