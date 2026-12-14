"""Document & ID scanner: turn an angled phone photo of a page or card into a flat scan."""

from .detect import find_document, Detection
from .geometry import order_corners, estimate_aspect_ratio, rectify
from .enhance import enhance
from .pipeline import scan_image, ScanResult

__all__ = [
    "find_document",
    "Detection",
    "order_corners",
    "estimate_aspect_ratio",
    "rectify",
    "enhance",
    "scan_image",
    "ScanResult",
]
