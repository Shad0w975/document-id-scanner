import json
import os
import sys

import numpy as np
import cv2
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scanner import find_document, order_corners, estimate_aspect_ratio, rectify, enhance, scan_image
from scanner.geometry import classify_document, is_convex, quad_area
from scanner.interactive import CornerEditor
from scanner.pdf import save_pdf
from tools.make_synthetic import make_sample, project_document


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    os.makedirs(out / "gt")
    rng = np.random.default_rng(123)
    # indices 0..2 are pages, 7 and 8 are ID cards
    return out, [make_sample(rng, i, str(out)) for i in (0, 1, 2, 7, 8)]


def test_order_corners_any_input_order():
    q = np.array([[10, 10], [200, 20], [190, 300], [5, 280]], np.float32)
    for perm in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        assert np.allclose(order_corners(q[perm]), q)


def test_convex_and_area():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
    assert is_convex(sq)
    assert quad_area(sq) == pytest.approx(100.0)
    bow = np.array([[0, 0], [10, 10], [10, 0], [0, 10]], np.float32)
    assert not is_convex(bow)


@pytest.mark.parametrize("w_mm,h_mm", [(210, 297), (297, 210), (85.6, 53.98)])
def test_aspect_ratio_from_perspective(w_mm, h_mm):
    rng = np.random.default_rng(1)
    for _ in range(10):
        uv, f = project_document(rng, w_mm, h_mm, 1280, 960)
        ratio, f_est = estimate_aspect_ratio(uv, (960, 1280))
        assert ratio == pytest.approx(w_mm / h_mm, rel=0.02)


def test_classify_document():
    assert classify_document(210 / 297) == "a4"
    assert classify_document(85.6 / 53.98) == "id"
    assert classify_document(1.0) == "free"


def test_detection_matches_ground_truth(samples):
    out, meta = samples
    for m in meta:
        img = cv2.imread(os.path.join(out, m["file"]))
        det = find_document(img)
        err = np.linalg.norm(det.quad - order_corners(np.array(m["corners"])), axis=1)
        assert err.max() < 0.01 * np.hypot(*img.shape[:2]), m["file"]


def test_rectify_output_proportions(samples):
    out, meta = samples
    for m in meta:
        img = cv2.imread(os.path.join(out, m["file"]))
        warped, H, kind = rectify(img, np.array(m["corners"], np.float32))
        assert kind == m["type"]
        long_short = max(warped.shape[:2]) / min(warped.shape[:2])
        expected = max(m["aspect_w_over_h"], 1 / m["aspect_w_over_h"])
        assert long_short == pytest.approx(expected, rel=0.01)


def test_enhance_modes():
    page = np.full((400, 300, 3), 230, np.uint8)
    cv2.putText(page, "TEXT", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
    shadow = np.linspace(0.6, 1.0, 300)[None, :, None]
    page = (page * shadow).astype(np.uint8)
    assert enhance(page, "color").shape == page.shape
    assert enhance(page, "gray").ndim == 2
    bw = enhance(page, "bw")
    assert set(np.unique(bw)) <= {0, 255}
    # the shadowed left margin must come out white, the text black
    assert bw[50:100, 5:30].mean() > 240
    assert bw[160:200, 60:250].min() == 0
    with pytest.raises(ValueError):
        enhance(page, "sepia")


def test_no_document_returns_full_frame():
    flat = np.full((480, 640, 3), 128, np.uint8)
    det = find_document(flat)
    assert det.method == "none"
    assert quad_area(det.quad) == pytest.approx(639 * 479, rel=0.01)


def test_corner_editor_drag():
    img = np.zeros((500, 800, 3), np.uint8)
    quad = np.array([[100, 100], [700, 100], [700, 400], [100, 400]], np.float32)
    ed = CornerEditor(img, quad, max_size=1000)
    ed.on_mouse(cv2.EVENT_LBUTTONDOWN, 102, 98)
    ed.on_mouse(cv2.EVENT_MOUSEMOVE, 150, 120)
    ed.on_mouse(cv2.EVENT_LBUTTONUP, 150, 120)
    assert np.allclose(ed.quad[0], [150, 120])
    ed.reset()
    assert np.allclose(ed.quad, quad)


def test_pdf_and_cli(samples, tmp_path):
    out, meta = samples
    from scan import main
    rc = main([str(out), "-o", str(tmp_path), "--mode", "bw", "--pdf", "all.pdf", "--debug"])
    assert rc == 0
    pngs = [f for f in os.listdir(tmp_path) if f.endswith("_scan.png")]
    assert len(pngs) == len(meta)
    assert os.path.getsize(tmp_path / "all.pdf") > 1000
    assert any(f.endswith("_steps.jpg") for f in os.listdir(tmp_path))


def test_scan_image_end_to_end(samples):
    out, meta = samples
    img = cv2.imread(os.path.join(out, meta[3]["file"]))     # an ID card
    r = scan_image(img, mode="color")
    assert r.doc_type == "id"
    assert r.scan.shape[:2] == (638, 1011)


def test_coloured_paper_keeps_its_colour():
    page = np.zeros((400, 300, 3), np.uint8)
    page[:] = (120, 220, 120)                       # green cover (BGR)
    shadow = np.linspace(0.6, 1.0, 300)[None, :, None]       # soft shadow from the left
    page = (page * shadow).astype(np.uint8)
    out = enhance(page, "color")
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    assert np.median(hsv[:, :, 1]) > 60             # still clearly green, not white
    # the shadow is gone: left and right edges have similar lightness
    L = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[:, :, 0].astype(float)
    L_in = cv2.cvtColor(page, cv2.COLOR_BGR2LAB)[:, :, 0].astype(float)
    assert abs(L[:, 10:40].mean() - L[:, 260:290].mean()) < 0.3 * abs(L_in[:, 10:40].mean() - L_in[:, 260:290].mean())
