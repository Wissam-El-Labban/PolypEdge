"""Interactive demo: left-click = point, left-drag = box, c = clear, q = quit."""
import sys

import cv2

from model import load_predictor, predict, timed
from segment import draw


class Demo:
    def __init__(self, path, device="auto"):
        bgr = cv2.imread(path)
        if bgr is None:
            raise SystemExit(f"Cannot read image: {path}")
        self.image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.predictor = load_predictor(device)
        self.predictor.set_image(self.image)
        predict(self.predictor, point=[0, 0])  # warm-up
        self.start, self.view, self.text = None, self.image, "click or drag a box"

    def mouse(self, event, x, y, flags, _):
        h, w = self.image.shape[:2]
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start:
            (x0, y0), self.start = self.start, None
            if abs(x - x0) > 5 and abs(y - y0) > 5:
                kw = {"box": [min(x, x0), min(y, y0), max(x, x0), max(y, y0)]}
            else:
                kw = {"point": [x, y]}
            (mask, _), ms = timed(self.predictor, predict, self.predictor, **kw)
            self.view = draw(self.image, mask, **kw)
            self.text = f"{next(iter(kw))}  decoder {ms:.0f} ms  area {100 * mask.mean():.1f}%"

    def run(self):
        cv2.namedWindow("demo")
        cv2.setMouseCallback("demo", self.mouse)
        while True:
            frame = cv2.cvtColor(self.view, cv2.COLOR_RGB2BGR)
            cv2.putText(frame, self.text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("demo", frame)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("c"):
                self.view, self.text = self.image, "click or drag a box"
            if key == ord("q") or cv2.getWindowProperty("demo", cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python src/demo.py IMAGE [cuda|cpu]")
    Demo(*sys.argv[1:3]).run()
