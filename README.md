# Document & ID Scanner

I built a scanner that turns a phone photo of a page, a receipt or an ID card, taken at an angle, into a flat, clean scan. This is the CamScanner problem. It finds the four corners of the document automatically and recovers the document's true proportions (A4 or ID-1 card) from the photo alone. It then removes the perspective and the shadows, and can save a whole folder of photos as one searchable PDF. I wrote it with classical computer vision only, with no neural networks, so every step can be explained and checked.

![demo](docs/demo.gif)

## Result

Corners were found automatically in **24 of 31 real phone photos** that I took, and all of them can be fixed with `--manual`. On a 100-image test set with exact ground truth, **95 % of documents had all 4 corners within 1 % of the image diagonal**. On that set the median corner error is **0.27 px** and the median aspect-ratio error is **0.12 %**.

## How to run

```bash
git clone https://github.com/Shad0w975/document-id-scanner
cd document-id-scanner
pip install -r requirements.txt
python scan.py samples/photos --mode bw --pdf scans.pdf --debug
```

The scans, a picture of every pipeline step (`--debug`) and `output/scans.pdf` are written to `output/`.

| what I want | command |
|---|---|
| one photo, colour scan | `python scan.py photo.jpg` |
| black & white "photocopy" look | `python scan.py photo.jpg --mode bw` |
| force ID-card proportions | `python scan.py card.jpg --type id` |
| check / drag the corners myself | `python scan.py photo.jpg --manual` |
| searchable PDF (English + Arabic) | `python scan.py photos/ --pdf notes.pdf --ocr --lang eng+ara` |
| run the tests | `python -m pytest -q tests` |
| measure accuracy | `python tools/make_synthetic.py --n 100 --seed 99 --out data/test && python evaluate.py --data data/test` |

`--ocr` needs the [Tesseract](https://github.com/tesseract-ocr/tesseract) program. Without it the PDF is still saved, just without a text layer. A step-by-step walkthrough with pictures is in [`demo.ipynb`](demo.ipynb).

## How it works

```
photo ──► downscale + morphological closing (erase the print)
      ──► edges: Canny on lightness + Canny on the a/b colour channels
      ──► three detectors propose outlines:
            contour  - largest contours approximated to 4 vertices
            region   - Otsu segmentation of the brightest / least-saturated region
            hough    - Hough lines, 2 direction families, every pair x pair -> quadrilateral
            (+ GrabCut when nothing scores well, + "band" proposals, see below)
      ──► score every outline, keep the best, refine each side with a line fit
      ──► estimate the true aspect ratio  ──► snap to A4 / Letter / ID-1
      ──► homography + inverse warping (cv2.warpPerspective)
      ──► shadow removal + colour / gray / adaptive-threshold black & white
      ──► PNG / PDF (optional OCR text layer)
```

**Scoring the outlines.** This was the most important part. A point on a candidate border counts only if an edge was detected there **and** the colours on the two sides of the border are clearly different, i.e. it is a *step*. Lines in the background are edges but not steps, because the colour is the same on both sides. Tile grout, table-cloth stripes and wood grain are all like that. This one test removed most false outlines. The score also checks that both sides are real borders close to each corner, which stops an outline from overshooting a corner along a background line.

**ID cards with a header band.** On many cards the inner edge of a coloured header is a stronger edge than the real card border. To catch this I made extra proposals in which one side is replaced by a parallel Hough line further out. A larger outline is accepted only if the extra strip does not look like the surface around the card. That keeps it from growing into a striped table cloth.

**True proportions from one photo.** I implemented the single-view rectangle method of Zhang & He (*Whiteboard scanning and image enhancement*, 2007). The four corners of a rectangle give enough constraints to estimate the camera focal length, and from it the real width/height ratio. When the view is almost straight-on the focal length cannot be measured, so I fall back to a typical phone focal length. The ratio is then snapped to A4 (1.414) or ID-1 (85.60 × 53.98 mm = 1.586) when it is within 6 %. A4 pages are saved at least at 150 dpi (1240 × 1754) and cards at least at 300 dpi (1011 × 638).

**Shadow removal.** For each channel I estimate the paper brightness with a morphological closing, which erases the dark print, followed by a median blur. Dividing by that estimate makes the paper evenly white. The estimate is never allowed to fall below 55 % of the paper level, so large dark areas like the photo on an ID card are not "corrected" to white. When the paper itself is coloured (a notebook cover, coloured forms), the `color` mode evens out only the lightness channel in LAB space, so the shadow disappears but the real colour is kept. The `bw` mode then applies an adaptive Gaussian threshold whose block size follows the page size.

## Results

### Real photos (31 photos I took with my phone, checked by eye)

| document | photos | outline correct automatically |
|---|---:|---:|
| A4 printed pages (one cut by the photo border) | 3 | 3 |
| university ID card | 5 | 5 |
| vehicle licence card | 4 | 4 |
| banknotes | 4 | 4 |
| phone lying on the table (any rectangle) | 4 | 3 |
| receipts folded in the middle | 4 | 1 |
| dark business card on a dark cloth | 3 | 0 |
| notebook cover (hand shadow, corner outside the photo) | 4 | 4 |
| **total** | **31** | **24** |

Most of the photos show personal documents, so I did not commit them. The photos in [`samples/photos`](samples/photos) are safe to share, and on the ID card I blurred the name, ID number, date, barcode and photo before publishing.

![page steps](samples/results/page_tilted_steps.jpg)

![ID card steps](samples/results/id_card_steps.jpg)

![notebook steps](samples/results/notebook_cover_steps.jpg)

### Synthetic test set (exact ground truth)

`tools/make_synthetic.py` renders pages and ID cards and places them on random procedural surfaces: wood, cloth, tiles, stripes and a plain desk, plus distractor objects. Each one is seen by a pinhole camera from a random 3D pose (tilt up to 35°, focal length 0.8–1.3 × image size). Then the image gets uneven light, a soft shadow, a colour cast, blur, noise and JPEG compression. I tuned the detector on two sets (seeds 7 and 2026) and report on a separate set (seed 99, 100 images). Per-image numbers are in [`docs/synthetic_results.csv`](docs/synthetic_results.csv).

| metric (100 images: 70 pages, 30 ID cards) | value |
|---|---|
| all 4 corners within 1 % of the diagonal | 95 / 100 (pages 69/70, cards 26/30) |
| corner error, median / mean | 0.27 px / 4.04 px |
| aspect-ratio error, median | 0.12 % |
| A4 / ID-1 type recognised | 95 / 100 |
| SSIM of the scan vs. the true flat page | 0.861 (0.885 with the true corners) |
| time per photo (1280 × 960) | about 0.1 s |

### Limitations

- **Folded or curled paper** is not a plane, so one homography cannot flatten it. On folded receipts the detector usually picks the larger flat half. Flatten the paper or use `--manual`.
- **Very low contrast** is hard. A dark card on a dark, textured cloth has almost no border edge. A white page on a white table is similar.
- Pages rotated more than about 45° in the photo come out rotated by 90°, because the corners are ordered by position, not by text direction.

## Project structure

```
scan.py                 command line tool
evaluate.py             accuracy on a labelled set (corner error, aspect ratio, SSIM)
demo.ipynb              step-by-step walkthrough with pictures
scanner/
  detect.py             edge maps, the three detectors, outline scoring, side refinement
  geometry.py           corner order, aspect-ratio estimation, A4 / ID-1 snapping, warping
  enhance.py            shadow removal, color / gray / bw modes
  pipeline.py           one-call scan_image() and drawing helpers
  pdf.py                multi-page and searchable PDF
  interactive.py        OpenCV window to drag the corners (--manual)
tools/
  make_synthetic.py     synthetic photos with exact ground truth
  make_demo_gif.py      builds docs/demo.gif
tests/test_scanner.py   unit + end-to-end tests (pytest)
samples/                example photos and their scans
```

## What I learned

The hard part was not detecting edges but deciding which edges belong to the document. Scoring each outline with a step test (different colours on the two sides) removed almost all the background lines that fooled my first version. Building a synthetic set with exact ground truth let me measure every change instead of guessing from a few photos. Recovering the true page proportions from a single photo with the focal-length constraint showed me how much geometry the four corners of one rectangle carry.

## Built with

Python · OpenCV · NumPy · Pillow · Tesseract (optional) — CSE381 Computer Vision, MSA University
