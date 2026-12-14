"""Clean-up of the flattened page: shadow removal and 'scanned' looks."""

import numpy as np
import cv2

MODES = ("color", "gray", "bw", "original")


def _background(channel, size):
    """Estimate the paper background (illumination) of one channel."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    bg = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, k)     # erase dark print
    return cv2.medianBlur(bg, 21)


def remove_shadows(image, floor=0.55):
    """Divide each channel by its estimated background -> even, white paper.

    The background (paper brightness under the local light) is found with a
    morphological closing that erases the print. Large dark areas such as a
    photo on an ID card are not print, so the estimate is never allowed to drop
    below `floor` x the paper level; otherwise those areas would be "corrected"
    to white.
    """
    size = max(15, (min(image.shape[:2]) // 40) | 1)
    chans = cv2.split(image) if image.ndim == 3 else [image]
    out = []
    for ch in chans:
        bg = _background(ch, size).astype(np.float32)
        paper = float(np.percentile(bg, 95))
        bg = np.maximum(bg, floor * paper)
        norm = ch.astype(np.float32) / np.maximum(bg, 1.0) * 255.0
        out.append(np.clip(norm, 0, 255).astype(np.uint8))
    return cv2.merge(out) if len(out) == 3 else out[0]


def _paper_is_coloured(image, max_saturation=0.25):
    """True when the dominant background of the page is clearly coloured."""
    if image.ndim != 3:
        return False
    small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    bright = hsv[:, :, 2] >= np.percentile(hsv[:, :, 2], 50)      # paper, not print
    return float(np.median(hsv[:, :, 1][bright])) / 255.0 > max_saturation


def _stretch(gray, low=1, high=99):
    lo, hi = np.percentile(gray, (low, high))
    if hi - lo < 10:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def enhance(warped, mode="color"):
    """Return the final scan in one of: color, gray, bw (black & white), original."""
    if mode == "original":
        return warped
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    flat = remove_shadows(warped)
    if mode == "color":
        if _paper_is_coloured(warped):
            # coloured paper / covers: even out the light on the lightness channel
            # only, so the real colour of the document is kept
            lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = remove_shadows(lab[:, :, 0])
            lab[:, :, 0] = _stretch(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _stretch(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    gray = _stretch(gray)
    if mode == "gray":
        return gray
    # bw: adaptive threshold on the shadow-free page, block size ~ text size
    block = max(15, (min(gray.shape[:2]) // 50) | 1)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, block, 12)
    # remove isolated salt-and-pepper dots left by paper texture
    return cv2.medianBlur(bw, 3)
