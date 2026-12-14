"""Measure detection and rectification accuracy on a labelled image set.

    python evaluate.py --data data/synthetic

The folder must contain ground_truth.json (written by tools/make_synthetic.py,
or by hand for real photos: file name + 4 corner points).
Reports, per image and overall:
  * corner error  - distance between detected and true corners (pixels)
  * success       - all four corners within 1 % of the image diagonal
  * aspect error  - estimated vs. true width/height ratio
  * type          - A4 / ID-1 classification from the estimated ratio
  * SSIM          - similarity between the flattened scan and the true flat page
"""

import argparse
import json
import os
import time

import numpy as np
import cv2

from scanner import find_document, order_corners, estimate_aspect_ratio
from scanner.geometry import classify_document

try:
    from skimage.metrics import structural_similarity
except ImportError:          # SSIM is optional
    structural_similarity = None


def warp_to(img, quad, size):
    w, h = size
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = cv2.getPerspectiveTransform(order_corners(quad), dst)
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_AREA)


def ssim(a, b):
    if structural_similarity is None:
        return float("nan")
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return float(structural_similarity(ga, gb, data_range=255))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--csv", default=None, help="optional per-image CSV output")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data, "ground_truth.json")))
    rows = []
    for m in meta:
        img = cv2.imread(os.path.join(a.data, m["file"]))
        gt = order_corners(np.array(m["corners"], np.float32))
        t0 = time.perf_counter()
        det = find_document(img)
        dt = (time.perf_counter() - t0) * 1000
        err = np.linalg.norm(order_corners(det.quad) - gt, axis=1)
        diag = np.hypot(*img.shape[:2])
        ratio, _ = estimate_aspect_ratio(det.quad, img.shape)
        true_ratio = m["aspect_w_over_h"]
        row = {
            "file": m["file"], "method": det.method,
            "mean_err": float(err.mean()), "max_err": float(err.max()),
            "success": bool(err.max() <= 0.01 * diag),
            "aspect_err_pct": float(abs(ratio - true_ratio) / true_ratio * 100),
            "type_ok": classify_document(ratio) == m["type"],
            "ms": dt,
        }
        if "flat" in m:
            flat = cv2.imread(os.path.join(a.data, m["flat"]))
            size = (flat.shape[1], flat.shape[0])
            row["ssim"] = ssim(warp_to(img, det.quad, size), flat)
            row["ssim_gt"] = ssim(warp_to(img, gt, size), flat)   # best possible
        rows.append(row)
        print(f"{m['file']:16s} {det.method:8s} mean {row['mean_err']:6.2f}px  max {row['max_err']:6.2f}px  "
              f"aspect {row['aspect_err_pct']:5.2f}%  type {'ok ' if row['type_ok'] else 'BAD'}  "
              + (f"SSIM {row['ssim']:.3f}/{row['ssim_gt']:.3f}" if 'ssim' in row else ""))

    n = len(rows)
    succ = sum(r["success"] for r in rows)
    print("\n=== summary ===")
    print(f"images                : {n}")
    print(f"detection success     : {succ}/{n} ({100 * succ / n:.1f} %)  [all corners within 1 % of diagonal]")
    print(f"corner error          : mean {np.mean([r['mean_err'] for r in rows]):.2f} px, "
          f"median {np.median([r['mean_err'] for r in rows]):.2f} px")
    print(f"aspect-ratio error    : median {np.median([r['aspect_err_pct'] for r in rows]):.2f} %")
    print(f"document type correct : {sum(r['type_ok'] for r in rows)}/{n}")
    if rows and "ssim" in rows[0]:
        print(f"SSIM vs. flat page    : {np.nanmean([r['ssim'] for r in rows]):.3f} "
              f"(ground-truth corners give {np.nanmean([r['ssim_gt'] for r in rows]):.3f})")
    print(f"time per image        : {np.mean([r['ms'] for r in rows]):.0f} ms")
    methods = {}
    for r in rows:
        methods[r["method"]] = methods.get(r["method"], 0) + 1
    print("winning detector      : " + ", ".join(f"{k} {v}" for k, v in sorted(methods.items())))
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
