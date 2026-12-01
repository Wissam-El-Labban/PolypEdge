"""Sloppy box prompts: how much do FP32 and the compressed files lose when the user's box is shifted or loose?
Test set: all Kvasir-SEG images except the 16 calibration images (984). Each image is encoded once per model."""
import csv
import json
import os
import time

import numpy as np
import torch

from evaluate import DATA, dice_iou, load, prompts_from_mask
from export import MODELS, load_packed
from model import ROOT, load_predictor, predict
from rounding import boot

OUT = ROOT / "results"
# (name, kind, fraction): shift moves the box by frac * (w, h) in a random direction; loose grows each side by frac
PERTURB = [("tight", None, 0), ("shift 10%", "shift", .10), ("shift 20%", "shift", .20),
           ("loose 10%", "loose", .10), ("loose 25%", "loose", .25)]


def sloppy_box(box, kind, frac, shape, rng):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if kind == "shift":
        a = rng.uniform(0, 2 * np.pi)
        dx, dy = frac * w * np.cos(a), frac * h * np.sin(a)
        x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
    elif kind == "loose":
        x0, x1, y0, y1 = x0 - frac * w, x1 + frac * w, y0 - frac * h, y1 + frac * h
    H, W = shape
    return [int(round(np.clip(x0, 0, W - 1))), int(round(np.clip(y0, 0, H - 1))),
            int(round(np.clip(x1, 1, W))), int(round(np.clip(y1, 1, H)))]


def fills(box, shape):
    x0, y0, x1, y1 = box
    fill = np.zeros(shape, bool)
    fill[y0:y1, x0:x1] = True
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    ell = ((xx - (x0 + x1) / 2) / max((x1 - x0) / 2, 1)) ** 2 + ((yy - (y0 + y1) / 2) / max((y1 - y0) / 2, 1)) ** 2 <= 1
    return {"box fill": fill, "ellipse fill": ell}


def main():
    start = time.time()
    cal = set(json.loads((ROOT / "data" / "calib.json").read_text())["names"])
    names = sorted(n for n in os.listdir(DATA / "images") if n.endswith(".jpg") and n not in cal)
    assert len(names) == 984, len(names)

    # Fixed sloppy boxes, the same for every model.
    rng = np.random.default_rng(0)
    boxes, shapes = {}, {}
    for n in names:
        _, gt = load(n)
        tight = prompts_from_mask(gt)[1]
        shapes[n] = gt.shape
        boxes[n] = {p: sloppy_box(tight, k, f, gt.shape, rng) for p, k, f in PERTURB}

    dice = {}  # (config, perturbation) -> array over names
    per_image = []
    for n in names:
        _, gt = load(n)
        for p, _, _ in PERTURB:
            for cfg, m in fills(boxes[n][p], gt.shape).items():
                dice.setdefault((cfg, p), []).append(dice_iou(m, gt)[0])
    print("fills done", f"{time.time() - start:.0f}s", flush=True)

    models = {"FP32": lambda: load_predictor("auto"),
              "Mixed 35MB": lambda: load_packed(MODELS / "mixed35.pedge"),
              "Mixed 25MB": lambda: load_packed(MODELS / "mixed25.pedge")}
    for cfg, make in models.items():
        pred = make()
        for n in names:
            image, gt = load(n)
            pred.set_image(image)
            for p, _, _ in PERTURB:
                mask, _ = predict(pred, box=boxes[n][p])
                d = float(dice_iou(mask, gt)[0])
                dice.setdefault((cfg, p), []).append(d)
                per_image.append(dict(config=cfg, perturbation=p, name=n, box=boxes[n][p], dice=round(d, 4)))
        del pred
        torch.cuda.empty_cache()
        print(cfg, {p: round(float(np.mean(dice[cfg, p])), 3) for p, _, _ in PERTURB}, f"{time.time() - start:.0f}s",
              flush=True)

    rows = []
    for (cfg, p), v in dice.items():
        v, tight = np.array(v), np.array(dice[cfg, "tight"])
        fp = np.array(dice["FP32", p])
        lo, hi = boot(v - tight, np.random.default_rng(0))
        flo, fhi = boot(v - fp, np.random.default_rng(0))
        rows.append(dict(config=cfg, perturbation=p, n=len(v), box_dice=round(float(v.mean()), 3),
                         vs_tight_lo=lo, vs_tight_hi=hi, vs_fp32_lo=flo, vs_fp32_hi=fhi))
    fp32_tight = float(np.mean(dice["FP32", "tight"]))
    assert abs(fp32_tight - 0.942) < 0.002, fp32_tight  # matches full_eval.csv
    for path, data in (("sloppy_prompts.csv", rows), ("sloppy_prompts_per_image.csv", per_image)):
        with open(OUT / path, "w", newline="") as f:
            w = csv.DictWriter(f, data[0].keys())
            w.writeheader()
            w.writerows(data)
    print("done", f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
