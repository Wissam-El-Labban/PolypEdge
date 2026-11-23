"""Segment one object from a point or a box, and save an overlay."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from model import load_predictor, predict, timed


def draw(image_rgb, mask, point=None, box=None):
    out = image_rgb.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([30, 220, 90])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
    if point is not None:
        cv2.circle(out, tuple(map(int, point)), 6, (255, 0, 0), -1)
    if box is not None:
        x0, y0, x1, y1 = map(int, box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 0), 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))
    g.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    a = p.parse_args()

    bgr = cv2.imread(a.image)
    if bgr is None:
        raise SystemExit(f"Cannot read image: {a.image}")
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    coords = a.point or a.box
    if any(not 0 <= x <= w for x in coords[0::2]) or any(not 0 <= y <= h for y in coords[1::2]):
        raise SystemExit(f"Prompt is outside the image ({w}x{h})")
    if a.box and (a.box[0] >= a.box[2] or a.box[1] >= a.box[3]):
        raise SystemExit("Box must satisfy X0 < X1 and Y0 < Y1")

    predictor = load_predictor(a.device)
    for _ in range(3):  # warm-up, not timed
        predictor.set_image(image)
        predict(predictor, a.point, a.box)
    _, enc_ms = timed(predictor, predictor.set_image, image)
    (mask, iou), dec_ms = timed(predictor, predict, predictor, a.point, a.box)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(a.out, cv2.cvtColor(draw(image, mask, a.point, a.box), cv2.COLOR_RGB2BGR)):
        raise SystemExit(f"Cannot write {a.out}")
    print(f"device:         {predictor.device}")
    print(f"mask area:      {int(mask.sum())} px ({100 * mask.mean():.1f}% of image)")
    print(f"predicted IoU:  {iou:.3f}")
    print(f"encoder:        {enc_ms:.1f} ms (includes preprocessing)")
    print(f"decoder:        {dec_ms:.1f} ms (includes prompt encoding)")
    print(f"saved:          {a.out}")
    if not mask.any():
        raise SystemExit("WARNING: the mask is empty")


if __name__ == "__main__":
    main()
