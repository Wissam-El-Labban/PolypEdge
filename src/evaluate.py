"""Dice/IoU on the Kvasir-SEG sample, plus encoder/decoder latency."""
import argparse
import csv
import json
import statistics as st

import cv2
import numpy as np
import torch

from model import ROOT, load_predictor, predict, timed
from segment import draw

DATA = ROOT / "data" / "kvasir-seg" / "Kvasir-SEG"


def dice_iou(a, b):
    inter, total = np.logical_and(a, b).sum(), a.sum() + b.sum()
    return (1.0, 1.0) if total == 0 else (2 * inter / total, inter / (total - inter))


def prompts_from_mask(gt):
    """Simulated user: most interior point, and the tight bounding box."""
    # Some masks have stray single-pixel specks far from the polyp that would stretch the box.
    # Ignore components under 20 px for prompting only; scoring still uses the full mask.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= 20]
    if keep:
        gt = np.isin(labels, keep)
    # Pad so the image border counts as an edge of the object.
    dist = cv2.distanceTransform(np.pad(gt, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(dist.argmax(), dist.shape)
    ys, xs = np.nonzero(gt)
    return [int(x), int(y)], [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def load(name):
    image = cv2.cvtColor(cv2.imread(str(DATA / "images" / name)), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(DATA / "masks" / name), cv2.IMREAD_GRAYSCALE) > 127
    assert image.shape[:2] == gt.shape and gt.any(), name
    return image, gt


def score(p, names):
    """One row per image and prompt type."""
    rows = []
    for name in names:
        image, gt = load(name)
        point, box = prompts_from_mask(gt)
        assert gt[point[1], point[0]]
        p.set_image(image)
        assert torch.isfinite(p.features).all(), f"non-finite features: {name}"
        for kind, kw in (("point", {"point": point}), ("box", {"box": box})):
            mask, pred_iou = predict(p, **kw)
            d, i = dice_iou(mask, gt)
            rows.append(dict(name=name, prompt=kind, dice=round(float(d), 4), iou=round(float(i), 4),
                             pred_iou=round(pred_iou, 4), gt_frac=round(float(gt.mean()), 4), empty=int(not mask.any())))
    return rows


def no_model_baselines(names):
    """Dice from filling the given box, or the ellipse inside it, with no model at all."""
    r = {"full_image": [], "box_fill": [], "ellipse_fill": []}
    for name in names:
        _, gt = load(name)
        x0, y0, x1, y1 = prompts_from_mask(gt)[1]
        fill = np.zeros(gt.shape, bool)
        fill[y0:y1, x0:x1] = True
        yy, xx = np.mgrid[:gt.shape[0], :gt.shape[1]]
        ell = ((xx - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2 + ((yy - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2 <= 1
        r["full_image"].append(dice_iou(np.ones(gt.shape, bool), gt)[0])
        r["box_fill"].append(dice_iou(fill, gt)[0])
        r["ellipse_fill"].append(dice_iou(ell, gt)[0])
    return {k: round(float(np.mean(v)), 3) for k, v in r.items()}


def latency(device, names, warmup, runs):
    p = load_predictor(device)
    enc, dec = [], []
    for i in range(warmup + runs):
        image, gt = load(names[i % len(names)])
        _, box = prompts_from_mask(gt)
        _, e = timed(p, p.set_image, image)
        _, d = timed(p, predict, p, None, box)
        if i >= warmup:
            enc.append(e)
            dec.append(d)
    return {f"{k}_{s}_ms": round(float(f(v)), 1) for k, v in (("encoder", enc), ("decoder", dec))
            for s, f in (("median", np.median), ("p95", lambda x: np.percentile(x, 95)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-threads", type=int, default=4)
    a = ap.parse_args()
    one, zero = np.ones((4, 4), bool), np.zeros((4, 4), bool)
    assert dice_iou(one, one) == (1, 1) and dice_iou(one, zero) == (0, 0)

    names = json.loads((ROOT / "data" / "sample.json").read_text())["names"]
    p = load_predictor("auto")
    rows = score(p, names)
    out = ROOT / "results"
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    summary = {"n_images": len(names), "rows": len(rows)}
    for kind in ("point", "box"):
        r = [x for x in rows if x["prompt"] == kind]
        ds = [x["dice"] for x in r]
        summary[kind] = dict(dice_mean=round(st.mean(ds), 3), dice_median=round(st.median(ds), 3),
                             dice_min=min(ds), iou_mean=round(st.mean(x["iou"] for x in r), 3),
                             dice_below_0_5=sum(x < .5 for x in ds), empty=sum(x["empty"] for x in r))

    # Best, median and worst case per prompt type: prediction (green) beside ground truth (blue).
    (out / "overlays").mkdir(exist_ok=True)
    for kind in ("point", "box"):
        r = sorted((x for x in rows if x["prompt"] == kind), key=lambda x: x["dice"])
        for label, x in (("worst", r[0]), ("median", r[len(r) // 2]), ("best", r[-1])):
            image, gt = load(x["name"])
            point, box = prompts_from_mask(gt)
            kw = {"point": point} if kind == "point" else {"box": box}
            p.set_image(image)
            left, right = draw(image, predict(p, **kw)[0], **kw), draw(image, gt)
            right[gt] = (0.5 * image[gt] + 0.5 * np.array([60, 120, 255])).astype(np.uint8)
            pair = cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out / "overlays" / f"{kind}_{label}_dice{x['dice']:.2f}.png"), pair)

    if torch.cuda.is_available():
        summary["latency_gpu"] = latency("cuda", names, 10, 50)
    torch.set_num_threads(a.cpu_threads)
    summary[f"latency_cpu_{a.cpu_threads}threads"] = latency("cpu", names, 3, 20)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
