"""Find the four corners of a document (page, receipt or ID card) in a photo.

Three independent detectors propose candidate quadrilaterals:

1. contour  - Canny edges -> contours -> polygon approximation to 4 vertices
2. region   - the document is usually brighter / differently coloured than the
              surface it lies on, so a segmentation of the largest bright region
              gives a second outline that does not depend on strong edges
3. hough    - Hough lines on the edge map, grouped into two dominant directions;
              the outermost line of each group gives the four page borders and
              their intersections give the corners (works when a corner is
              hidden or the outline is broken)

Every candidate is scored by how much of its perimeter lies on real image edges
and how much of the image it covers; the best one wins.
"""

from dataclasses import dataclass, field

import numpy as np
import cv2

from .geometry import order_corners, quad_area, is_convex

WORK_HEIGHT = 720          # detection runs on a downscaled copy for speed
MIN_AREA_FRAC = 0.08       # document must cover at least 8 % of the photo


@dataclass
class Detection:
    quad: np.ndarray                      # 4x2 float32, full-resolution, TL TR BR BL
    method: str                           # contour / region / hough / none
    score: float
    candidates: list = field(default_factory=list)
    edges: np.ndarray = None              # edge map at working size (for debugging)
    scale: float = 1.0


def _auto_canny(gray, sigma=0.33):
    v = float(np.median(gray))
    lo = int(max(0, (1.0 - sigma) * v))
    hi = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gray, lo, max(hi, lo + 30))


def _prepare(image):
    h, w = image.shape[:2]
    scale = WORK_HEIGHT / float(h) if h > WORK_HEIGHT else 1.0
    small = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale != 1.0 else image.copy()
    # Closing removes the text/print inside the page so that only the page border
    # remains as a strong edge.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = cv2.morphologyEx(lab[:, :, 0], cv2.MORPH_CLOSE, kernel, iterations=2)
    raw = _auto_canny(cv2.GaussianBlur(L, (5, 5), 0))
    # Colour edges: a grey page/card on a green or blue surface can have almost
    # the same brightness as the background, but differs in the a/b channels.
    for c in (1, 2):
        ch = cv2.GaussianBlur(lab[:, :, c], (7, 7), 0)
        if int(ch.max()) - int(ch.min()) < 12:
            continue
        ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, kernel)
        raw |= cv2.Canny(ch, 8, 20)
    # a second, more sensitive edge map for low-contrast pages (grey paper on a
    # light surface); false edges are filtered later by the boundary test
    soft = cv2.Canny(cv2.GaussianBlur(L, (7, 7), 0), 10, 30)
    edges = cv2.dilate(raw, np.ones((3, 3), np.uint8), iterations=1)
    soft = cv2.dilate(soft, np.ones((3, 3), np.uint8), iterations=1)
    return small, raw, edges, soft, scale


def _valid(q, shape):
    h, w = shape[:2]
    if q is None or len(q) != 4:
        return False
    q = np.asarray(q, dtype=np.float32).reshape(4, 2)
    if not is_convex(q):
        return False
    area = quad_area(q)
    if area < MIN_AREA_FRAC * w * h:
        return False
    # corners may be a little outside the frame (page cut by the border) but not far
    margin = 0.05 * max(w, h)
    if (q[:, 0] < -margin).any() or (q[:, 0] > w + margin).any():
        return False
    if (q[:, 1] < -margin).any() or (q[:, 1] > h + margin).any():
        return False
    # a quad hugging the photo frame is the background, not the document
    near = 0.015 * max(w, h)
    touching = sum([(q[:, 0] < near).sum() >= 2, (q[:, 0] > w - 1 - near).sum() >= 2,
                    (q[:, 1] < near).sum() >= 2, (q[:, 1] > h - 1 - near).sum() >= 2])
    if touching >= 3:
        return False
    # interior angles must be plausible for a rectangle seen in perspective
    o = order_corners(q)
    for i in range(4):
        a, b, c = o[i - 1], o[i], o[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        if not 35 <= ang <= 145:
            return False
    return True


def _approx_quad(contour):
    peri = cv2.arcLength(contour, True)
    for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(contour, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    # Fall back to the convex hull, then to the 4 hull points that make the
    # largest quadrilateral.
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float32)
    if len(hull) < 4:
        return None
    approx = cv2.approxPolyDP(hull.reshape(-1, 1, 2), 0.02 * peri, True).reshape(-1, 2)
    if len(approx) == 4:
        return approx.astype(np.float32)
    return _largest_inscribed_quad(hull)


def _largest_inscribed_quad(hull):
    """Pick the 4 hull vertices with the largest enclosed area (greedy, fast)."""
    pts = hull
    if len(pts) > 40:
        idx = np.linspace(0, len(pts) - 1, 40).astype(int)
        pts = pts[idx]
    # extreme points along the two diagonals are a very good starting guess
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    q = np.array([pts[np.argmin(s)], pts[np.argmax(d)],
                  pts[np.argmax(s)], pts[np.argmin(d)]], dtype=np.float32)
    return q


def _contour_candidates(edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
    out = []
    for c in contours:
        q = _approx_quad(c)
        if q is not None:
            out.append(q)
    return out


def _region_candidates(small):
    """Segment the document as the largest region that differs from the background."""
    out = []
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    channels = [
        cv2.GaussianBlur(lab[:, :, 0], (7, 7), 0),                 # lightness
        cv2.GaussianBlur(255 - hsv[:, :, 1], (7, 7), 0),           # paper is low-saturation
    ]
    h, w = small.shape[:2]
    for ch in channels:
        _, th = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for mask in (th, 255 - th):
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            if n <= 1:
                continue
            i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, bw, bh, area = stats[i]
            # a region that fills the whole frame is the background, not the page
            if area > 0.97 * w * h:
                continue
            comp = (labels == i).astype(np.uint8) * 255
            cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cs:
                q = _approx_quad(max(cs, key=cv2.contourArea))
                if q is not None:
                    out.append(q)
    return out


def _line_intersection(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    x, y = np.linalg.solve(A, np.array([r1, r2]))
    return np.array([x, y], dtype=np.float32)


def _suppress_lines(lines, rho_tol, theta_tol=np.radians(4)):
    """Keep only the strongest of several almost identical Hough lines."""
    kept = []
    for r, t in lines:
        dup = False
        for r2, t2 in kept:
            dt = abs(t - t2)
            if dt < theta_tol and abs(r - r2) < rho_tol:
                dup = True
            elif abs(dt - np.pi) < theta_tol and abs(r + r2) < rho_tol:
                dup = True
            if dup:
                break
        if not dup:
            kept.append((r, t))
    return kept


def _detect_lines(edges, max_lines=14):
    h, w = edges.shape[:2]
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(0.10 * min(h, w)))
    if lines is None:
        return []
    lines = _suppress_lines([tuple(l) for l in lines[:200, 0, :]], rho_tol=0.025 * min(h, w))
    return lines[:max_lines]


def _hough_candidates(edges, scorer, max_lines=14):
    """Page borders from Hough lines: try every pair of lines from each of the two
    dominant directions and keep the quadrilaterals best supported by edges."""
    lines = _detect_lines(edges, max_lines)
    if len(lines) < 4:
        return []
    theta = np.array([t for _, t in lines])
    feats = np.stack([np.cos(2 * theta), np.sin(2 * theta)], axis=1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _, labels, _ = cv2.kmeans(feats, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    fa = [lines[i] for i in np.where(labels == 0)[0]]
    fb = [lines[i] for i in np.where(labels == 1)[0]]
    if len(fa) < 2 or len(fb) < 2:
        return []
    best = []
    for i in range(len(fa)):
        for j in range(i + 1, len(fa)):
            for k in range(len(fb)):
                for m in range(k + 1, len(fb)):
                    pts = [_line_intersection(a, b) for a in (fa[i], fa[j]) for b in (fb[k], fb[m])]
                    if any(p is None for p in pts):
                        continue
                    q = order_corners(np.array(pts))
                    if not _valid(q, edges.shape):
                        continue
                    best.append((scorer(q), q))
    best.sort(key=lambda z: z[0], reverse=True)
    return [q for _, q in best[:3]]


def _grabcut_candidates(small):
    """Foreground segmentation seeded by the photo border (slowest, last resort)."""
    h, w = small.shape[:2]
    f = 360.0 / max(h, w)
    img = cv2.resize(small, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    mask = np.zeros(img.shape[:2], np.uint8)
    m = max(4, int(0.02 * max(img.shape[:2])))
    rect = (m, m, img.shape[1] - 2 * m, img.shape[0] - 2 * m)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return []
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return []
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == i).astype(np.uint8) * 255
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return []
    q = _approx_quad(max(cs, key=cv2.contourArea))
    return [] if q is None else [q / f]


class _Scorer:
    """Scores a candidate outline by how much it looks like a real document border.

    A border point counts when (a) an edge was detected there and (b) the colour
    on the two sides of the border is clearly different (a *step*). Thin lines in
    the background - tile grout, table stripes, wood grain - are edges but not
    steps (same colour on both sides), so outlines built from them score low.
    """

    def __init__(self, small, edges, offset=6, step_thresh=10.0):
        self.support = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        self.lab = lab
        self.h, self.w = small.shape[:2]
        self.offset = offset
        self.step_thresh = step_thresh

    def _side_hits(self, p, r):
        """Boolean array along the segment p->r: True where it is a real border."""
        L = np.linalg.norm(r - p)
        n = int(max(L / 2, 8))
        t = np.linspace(0.02, 0.98, n)
        xs = p[0] + t * (r[0] - p[0])
        ys = p[1] + t * (r[1] - p[1])
        d = (r - p) / max(L, 1e-6)
        nx, ny = -d[1] * self.offset, d[0] * self.offset
        xa, ya, xb, yb = xs + nx, ys + ny, xs - nx, ys - ny
        ok = ((xs >= 0) & (xs < self.w) & (ys >= 0) & (ys < self.h) &
              (xa >= 0) & (xa < self.w) & (ya >= 0) & (ya < self.h) &
              (xb >= 0) & (xb < self.w) & (yb >= 0) & (yb < self.h))
        hits = np.full(n, np.nan)              # NaN = outside the photo (unknown)
        if ok.any():
            xi, yi = xs[ok].astype(int), ys[ok].astype(int)
            edge = self.support[yi, xi]
            ca = self.lab[ya[ok].astype(int), xa[ok].astype(int)]
            cb = self.lab[yb[ok].astype(int), xb[ok].astype(int)]
            step = np.linalg.norm(ca - cb, axis=1) > self.step_thresh
            hits[ok] = (edge & step).astype(float)
        return hits

    @staticmethod
    def _frac(h):
        known = h[~np.isnan(h)]
        if len(known) < 0.3 * len(h):          # mostly outside the photo
            return 0.5
        return float(known.mean())

    def side_fractions(self, q):
        o = order_corners(q).astype(np.float64)
        return [self._frac(self._side_hits(o[i], o[(i + 1) % 4])) for i in range(4)]

    def __call__(self, q):
        o = order_corners(q).astype(np.float64)
        hits = [self._side_hits(o[i], o[(i + 1) % 4]) for i in range(4)]
        fr = [self._frac(hh) for hh in hits]
        # corner evidence: both sides must be real borders right up to each corner
        # (an outline that overshoots a corner along a background line fails here)
        corner = []
        for i in range(4):
            # look at 5-15 % of the side length from the corner, so that rounded
            # corners (ID cards, phones) are not punished
            a, b = hits[i - 1], hits[i]
            na, nb = len(a), len(b)
            wa = a[na - max(4, int(0.15 * na)): na - int(0.05 * na)]
            wb = b[int(0.05 * nb): max(4, int(0.15 * nb))]
            corner.append(min(self._frac(wa), self._frac(wb)))
        quality = 0.6 * np.mean(fr) + 0.2 * min(fr) + 0.2 * min(corner)
        area = quad_area(q) / float(self.w * self.h)
        return quality * (0.75 + 0.25 * min(area / 0.5, 1.0))


def _contains(outer, inner, tol):
    poly = order_corners(outer).reshape(-1, 1, 2).astype(np.float32)
    return all(cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= -tol for x, y in inner)


def _extra_differs(scorer, outer, inner, ring=15, min_dist=12.0):
    """True when the strip added by the larger outline does not look like the
    surface around it (a card header band, a phone bezel) - i.e. it is part of
    the object rather than more of the background (table stripes, tiles)."""
    h, w = scorer.h, scorer.w
    m_out = np.zeros((h, w), np.uint8)
    m_in = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m_out, [order_corners(outer).astype(np.int32)], 255)
    cv2.fillPoly(m_in, [order_corners(inner).astype(np.int32)], 255)
    extra = cv2.subtract(m_out, cv2.dilate(m_in, np.ones((5, 5), np.uint8)))
    around = cv2.subtract(cv2.dilate(m_out, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)),
                          cv2.dilate(m_out, np.ones((5, 5), np.uint8)))
    if cv2.countNonZero(extra) < 30 or cv2.countNonZero(around) < 30:
        return False
    a = scorer.lab[extra > 0].mean(axis=0)
    b = scorer.lab[around > 0].mean(axis=0)
    return float(np.linalg.norm(a - b)) > min_dist


def _pick(cands, scorer):
    """Best candidate, but prefer an enclosing quad when it is also well supported
    (an ID card with a dark header band, a page with a printed frame ...)."""
    h, w = scorer.h, scorer.w
    cands = sorted(cands, key=lambda c: c[2], reverse=True)
    best = cands[0]
    changed = True
    while changed:
        changed = False
        b_area = quad_area(best[1])
        for c in cands:
            if quad_area(c[1]) < 1.08 * b_area:
                continue
            if not _contains(c[1], best[1], 0.02 * max(h, w)):
                continue
            if (min(scorer.side_fractions(c[1])) >= 0.8 and c[2] >= 0.95 * best[2]
                    and _extra_differs(scorer, c[1], best[1])):
                best, changed = c, True
                break
    return best


def _refine_sides(quad, gray_full, band=6):
    """Refine each side by a least-squares line fit on strong gradients near it."""
    gx = cv2.Sobel(gray_full, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_full, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    h, w = gray_full.shape[:2]
    o = order_corners(quad).astype(np.float64)
    new_lines = []
    for i in range(4):
        p, r = o[i], o[(i + 1) % 4]
        d = r - p
        L = np.linalg.norm(d)
        if L < 20:
            return quad
        d /= L
        nrm = np.array([-d[1], d[0]])
        pts, wts = [], []
        for t in np.linspace(0.1, 0.9, 60):            # skip the corners themselves
            base = p + t * L * d
            offs = np.arange(-band, band + 1)
            xs = np.round(base[0] + offs * nrm[0]).astype(int)
            ys = np.round(base[1] + offs * nrm[1]).astype(int)
            ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            if ok.sum() < 3:
                continue
            m = mag[ys[ok], xs[ok]]
            j = int(np.argmax(m))
            if m[j] < 30:
                continue
            pts.append([xs[ok][j], ys[ok][j]])
            wts.append(m[j])
        if len(pts) < 15:
            new_lines.append(None)
            continue
        pts = np.array(pts, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        new_lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        la, lb = new_lines[i - 1], new_lines[i]      # the two sides meeting at corner i
        if la is None or lb is None:
            out.append(o[i])
            continue
        (p1, d1), (p2, d2) = la, lb
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            out.append(o[i])
            continue
        s = np.linalg.solve(A, p2 - p1)
        c = p1 + s[0] * d1
        # never move a corner by more than a few pixels' band
        out.append(c if np.linalg.norm(c - o[i]) < 3 * band else o[i])
    return np.array(out, dtype=np.float32)


def _side_swap_candidates(q, lines, shape):
    """Replace one side of a good outline by a parallel detected line further out.

    ID cards and many forms have a coloured header/footer band whose inner edge
    can be stronger than the real border; this proposes the full outline. The new
    candidates are scored like all others, so a stripe or table edge outside the
    document only wins if it really looks like a better border.
    """
    o = order_corners(q).astype(np.float64)
    centre = o.mean(axis=0)
    out = []
    for i in range(4):
        p, r = o[i], o[(i + 1) % 4]
        d = (r - p) / np.linalg.norm(r - p)
        side_theta = np.arctan2(d[1], d[0]) + np.pi / 2      # normal direction
        nrm = np.array([np.cos(side_theta), np.sin(side_theta)])
        if np.dot((p + r) / 2 - centre, nrm) < 0:
            nrm = -nrm
        opp_mid = (o[(i + 2) % 4] + o[(i + 3) % 4]) / 2
        span = abs(np.dot(opp_mid - (p + r) / 2, nrm))
        for rho, theta in lines:
            ln = np.array([np.cos(theta), np.sin(theta)])
            if abs(abs(np.dot(ln, nrm)) - 1) > 1 - np.cos(np.radians(4)):
                continue                                  # not parallel
            # signed distance of the line from the side midpoint, along nrm
            mid = (p + r) / 2
            dist = (rho - np.dot(ln, mid)) / np.dot(ln, nrm)
            if not (3 < dist < 0.45 * span):
                continue
            # new side: the detected line, clipped by the two neighbouring sides
            a0, a1 = o[i - 1], o[i]                       # side before
            b0, b1 = o[(i + 1) % 4], o[(i + 2) % 4]       # side after
            pts = []
            for u, v in ((a0, a1), (b0, b1)):
                dv = v - u
                den = np.dot(ln, dv)
                if abs(den) < 1e-9:
                    pts = None
                    break
                t = (rho - np.dot(ln, u)) / den
                pts.append(u + t * dv)
            if pts is None:
                continue
            nq = o.copy()
            nq[i], nq[(i + 1) % 4] = pts[0], pts[1]
            if _valid(nq, shape):
                out.append(nq.astype(np.float32))
    return out


def find_document(image, refine=True):
    """Detect the document outline in a BGR image.

    Returns a Detection whose `quad` is in full-resolution pixel coordinates.
    When nothing plausible is found the whole frame is returned with method "none".
    """
    small, raw_edges, edges, soft_edges, scale = _prepare(image)
    scorer = _Scorer(small, raw_edges | soft_edges)
    cands = []

    def add(name, qs):
        for q in qs:
            q = order_corners(q)
            if _valid(q, small.shape):
                cands.append((name, q, scorer(q)))

    add("contour", _contour_candidates(edges))
    add("region", _region_candidates(small))
    add("hough", _hough_candidates(raw_edges, scorer))
    if not cands or max(c[2] for c in cands) < 0.75:
        add("contour", _contour_candidates(soft_edges))
        add("hough", _hough_candidates(cv2.erode(soft_edges, np.ones((3, 3), np.uint8)) | raw_edges, scorer))
    if not cands or max(c[2] for c in cands) < 0.75:
        add("grabcut", _grabcut_candidates(small))
    if cands:
        lines = _detect_lines(raw_edges | soft_edges, 30)
        top = sorted(cands, key=lambda c: c[2], reverse=True)[:3]
        for name, q, _ in top:
            add(name + "+band", _side_swap_candidates(q, lines, small.shape))

    H, W = image.shape[:2]
    if not cands:
        full = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
        return Detection(full, "none", 0.0, [], edges, scale)

    name, q, score = _pick(cands, scorer)
    quad = (q / scale).astype(np.float32)
    if refine:
        gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        quad = _refine_sides(quad, gray_full, band=max(4, int(round(3 / scale))))
    return Detection(order_corners(quad), name, float(score),
                     [(n, (c / scale).astype(np.float32), s) for n, c, s in cands],
                     edges, scale)
