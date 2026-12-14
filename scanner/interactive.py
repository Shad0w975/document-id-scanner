"""Small OpenCV window to check / correct the four corners by dragging them."""

import numpy as np
import cv2

from .geometry import order_corners

HELP = "drag corners | ENTER/SPACE: accept | R: reset | ESC: keep automatic result"


class CornerEditor:
    def __init__(self, image, quad, max_size=1000):
        h, w = image.shape[:2]
        self.f = min(1.0, max_size / float(max(h, w)))
        self.view = cv2.resize(image, (int(w * self.f), int(h * self.f)), interpolation=cv2.INTER_AREA)
        self.auto = order_corners(quad).astype(np.float32)
        self.pts = self.auto * self.f
        self.drag = None
        self.radius = 12

    @property
    def quad(self):
        return order_corners(self.pts / self.f)

    def on_mouse(self, event, x, y, flags=0, param=None):
        p = np.array([x, y], np.float32)
        if event == cv2.EVENT_LBUTTONDOWN:
            d = np.linalg.norm(self.pts - p, axis=1)
            i = int(np.argmin(d))
            self.drag = i if d[i] < 3 * self.radius else None
            if self.drag is None:             # click far from all corners: move the nearest one
                self.pts[i] = p
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            h, w = self.view.shape[:2]
            self.pts[self.drag] = [np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)]
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = None

    def reset(self):
        self.pts = self.auto * self.f

    def render(self):
        vis = self.view.copy()
        cv2.polylines(vis, [self.pts.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), 2, cv2.LINE_AA)
        for x, y in self.pts:
            cv2.circle(vis, (int(x), int(y)), self.radius, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(vis, HELP, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    def run(self, title="Adjust corners"):
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, self.on_mouse)
        result = self.auto
        while True:
            cv2.imshow(title, self.render())
            k = cv2.waitKey(20) & 0xFF
            if k in (13, 32):
                result = self.quad
                break
            if k in (ord("r"), ord("R")):
                self.reset()
            if k == 27:
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyWindow(title)
        return result
