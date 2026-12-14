"""Document & ID scanner - command line.

Examples
    python scan.py photos/page.jpg                      # one photo -> output/page_scan.png
    python scan.py photos/ --mode bw --pdf notes.pdf     # a folder -> one multi-page PDF
    python scan.py card.jpg --type id --mode color       # force ID-1 card proportions
    python scan.py page.jpg --manual                     # check / drag the corners first
    python scan.py photos/ --pdf notes.pdf --ocr --lang eng+ara   # searchable PDF
    python scan.py page.jpg --debug                      # also save the pipeline steps
"""

import argparse
import os
import sys
import time

import numpy as np
import cv2

from scanner import find_document, rectify, enhance
from scanner.enhance import MODES
from scanner.pipeline import draw_detection
from scanner.pdf import save_pdf, tesseract_available

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def collect(inputs):
    files = []
    for p in inputs:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMG_EXT))
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"skip: {p} not found", file=sys.stderr)
    return files


def imread(path):
    # np.fromfile + imdecode also works for paths with non-ASCII characters (Windows)
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def steps_figure(photo, det, warped, final, height=480):
    """Side-by-side strip: detection | edge map | flattened | final scan."""
    def fit(img):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        return cv2.resize(img, (max(1, int(w * height / h)), height), interpolation=cv2.INTER_AREA)
    edges = det.edges if det.edges is not None else np.zeros(photo.shape[:2], np.uint8)
    panels = [fit(draw_detection(photo, det)), fit(edges), fit(warped), fit(final)]
    labels = ["1. detected outline (%s)" % det.method, "2. edges", "3. perspective-corrected", "4. enhanced scan"]
    out = []
    for p, t in zip(panels, labels):
        bar = np.zeros((26, p.shape[1], 3), np.uint8)            # caption above the panel
        cv2.putText(bar, t, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(np.vstack([bar, p]))
        out.append(np.full((height + 26, 8, 3), 255, np.uint8))
    return np.hstack(out[:-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Flatten phone photos of documents and ID cards into clean scans.",
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("-o", "--out", default="output", help="output folder (default: output)")
    ap.add_argument("--mode", choices=MODES, default="color", help="look of the scan (default: color)")
    ap.add_argument("--type", dest="doc_type", default="auto", choices=["auto", "a4", "letter", "id", "free"],
                    help="document proportions; auto snaps to A4 / letter / ID-1 card when close")
    ap.add_argument("--pdf", default=None, help="also save all pages into this PDF (inside --out)")
    ap.add_argument("--ocr", action="store_true", help="make the PDF searchable (needs Tesseract)")
    ap.add_argument("--lang", default="eng", help="OCR language(s), e.g. eng+ara (default: eng)")
    ap.add_argument("--manual", action="store_true", help="show the corners and let me adjust them")
    ap.add_argument("--debug", action="store_true", help="also save a picture of every pipeline step")
    a = ap.parse_args(argv)

    files = collect(a.inputs)
    if not files:
        print("no images found", file=sys.stderr)
        return 1
    os.makedirs(a.out, exist_ok=True)
    if a.ocr and not tesseract_available():
        print("note: Tesseract not found - the PDF will be saved without a text layer", file=sys.stderr)

    pages = []
    for path in files:
        img = imread(path)
        if img is None:
            print(f"skip: cannot read {path}", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        det = find_document(img)
        quad = det.quad
        if a.manual:
            from scanner.interactive import CornerEditor
            quad = CornerEditor(img, quad).run(os.path.basename(path))
            det.quad = quad
        warped, _, kind = rectify(img, quad, doc_type=a.doc_type)
        final = enhance(warped, a.mode)
        dt = (time.perf_counter() - t0) * 1000
        name = os.path.splitext(os.path.basename(path))[0]
        imwrite(os.path.join(a.out, f"{name}_scan.png"), final)
        if a.debug:
            imwrite(os.path.join(a.out, f"{name}_steps.jpg"), steps_figure(img, det, warped, final))
        pages.append(final)
        flag = "" if det.method != "none" else "  (no outline found - whole photo used, try --manual)"
        print(f"{os.path.basename(path)} -> {name}_scan.png  [{det.method}, {kind}, "
              f"{final.shape[1]}x{final.shape[0]}, {dt:.0f} ms]{flag}")

    if a.pdf and pages:
        pdf_path = os.path.join(a.out, a.pdf)
        used = save_pdf(pages, pdf_path, ocr=a.ocr, lang=a.lang)
        print(f"saved {len(pages)} page(s) to {pdf_path}" + (" (searchable)" if used else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
