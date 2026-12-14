"""Save scanned pages as one PDF (optionally searchable with Tesseract OCR)."""

import io
import shutil

import numpy as np
import cv2
from PIL import Image


def _to_pil(img):
    if img.ndim == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def tesseract_available():
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None


def save_pdf(pages, path, dpi=150, ocr=False, lang="eng"):
    """Write a list of page images (numpy BGR / gray) to a multi-page PDF.

    With ocr=True every page gets an invisible text layer (Tesseract), so the
    PDF can be searched and text can be copied. Returns True if OCR was used.
    """
    if not pages:
        raise ValueError("no pages to save")
    if ocr and tesseract_available():
        import pytesseract
        from pypdf import PdfWriter, PdfReader
        writer = PdfWriter()
        for p in pages:
            data = pytesseract.image_to_pdf_or_hocr(_to_pil(p), extension="pdf", lang=lang,
                                                    config=f"--dpi {dpi}")
            for page in PdfReader(io.BytesIO(data)).pages:
                writer.add_page(page)
        with open(path, "wb") as fp:
            writer.write(fp)
        return True
    imgs = [_to_pil(p).convert("RGB") if p.ndim == 3 else _to_pil(p) for p in pages]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], resolution=float(dpi))
    return False
