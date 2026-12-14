"""One-call scanning: detect -> rectify -> enhance."""

from dataclasses import dataclass

import numpy as np
import cv2

from .detect import find_document, Detection
from .geometry import rectify
from .enhance import enhance


@dataclass
class ScanResult:
    scan: np.ndarray          # final enhanced page
    warped: np.ndarray        # flattened page before enhancement
    detection: Detection
    homography: np.ndarray
    doc_type: str             # a4 / letter / id / free


def scan_image(image, mode="color", doc_type="auto", refine=True):
    det = find_document(image, refine=refine)
    warped, H, kind = rectify(image, det.quad, doc_type=doc_type)
    return ScanResult(enhance(warped, mode), warped, det, H, kind)


def draw_detection(image, det, color=(0, 200, 0)):
    """Overlay the detected outline and numbered corners on a copy of the photo."""
    vis = image.copy()
    t = max(2, int(round(min(image.shape[:2]) / 250)))
    q = det.quad.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [q], True, color, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(det.quad):
        cv2.circle(vis, (int(x), int(y)), 4 * t, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(vis, "TL TR BR BL".split()[i], (int(x) + 6 * t, int(y) - 6 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (0, 0, 255), max(1, t // 2), cv2.LINE_AA)
    return vis
