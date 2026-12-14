"""Build docs/demo.gif: photo -> detected outline -> flattened -> enhanced scan."""

import os
import sys

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scanner import find_document, rectify, enhance          # noqa: E402
from scanner.pipeline import draw_detection                  # noqa: E402

W, H = 720, 480


def canvas(img, caption):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    f = min((W - 20) / w, (H - 60) / h)
    img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    c = np.full((H, W, 3), 245, np.uint8)
    y0, x0 = 50 + (H - 60 - img.shape[0]) // 2, (W - img.shape[1]) // 2
    c[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    cv2.putText(c, caption, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))


def frames_for(path, mode, name):
    img = cv2.imread(path)
    det = find_document(img)
    warped, _, kind = rectify(img, det.quad)
    final = enhance(warped, mode)
    return [canvas(img, f"{name}: phone photo"),
            canvas(draw_detection(img, det), f"{name}: corners found automatically"),
            canvas(warped, f"{name}: perspective corrected ({kind.upper()})"),
            canvas(final, f"{name}: enhanced scan ({mode})")]


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    frames = (frames_for(os.path.join(root, "samples/photos/page_tilted.jpg"), "bw", "Page")
              + frames_for(os.path.join(root, "samples/photos/id_card.jpg"), "color", "ID card"))
    out = os.path.join(root, "docs", "demo.gif")
    frames = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=1400, loop=0, optimize=False)
    print("saved", out, os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
