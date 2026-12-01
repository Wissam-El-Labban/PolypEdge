"""Bigger promptable models on the same 984 images and prompts: SAM ViT-B and EfficientViT-SAM L1/L2 (L0 for latency).
    python more_baselines.py            # Dice on the GPU
    python more_baselines.py --latency  # encoder latency, GPU and CPU (run with nothing else on the machine)
Both write into results/more_baselines.json."""
import json
import os
import sys
import time

import numpy as np
import torch

from evaluate import DATA, load, prompts_from_mask, score
from model import ROOT, load_predictor, predict, timed

OUT = ROOT / "results" / "more_baselines.json"
MODELS = ("sam_vit_b", "l1", "l2")


def make(name, device):
    if name == "sam_vit_b":
        from segment_anything import SamPredictor, sam_model_registry
        sam = sam_model_registry["vit_b"](checkpoint=str(ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"))
        return SamPredictor(sam.to(device).eval())
    return load_predictor(device, name)


def test_names():
    cal = set(json.loads((ROOT / "data" / "calib.json").read_text())["names"])
    names = sorted(n for n in os.listdir(DATA / "images") if n.endswith(".jpg") and n not in cal)
    assert len(names) == 984, len(names)
    return names


def latency(p, names, warmup, runs):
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
    report = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = test_names()
    with torch.inference_mode():
        if "--latency" in sys.argv:
            torch.set_num_threads(4)
            for name in ("l0", *MODELS):
                r = report.setdefault(name, {})
                for dev, (w, n) in (("cuda", (5, 50)), ("cpu", (2, 20))):
                    p = make(name, dev)
                    r[f"latency_{dev}"] = latency(p, names, w, n)
                    del p
                    torch.cuda.empty_cache()
                    print(name, dev, r[f"latency_{dev}"], flush=True)
                OUT.write_text(json.dumps(report, indent=1))
            return
        for name in MODELS:
            start = time.time()
            p = make(name, "cuda")
            params = sum(x.numel() for x in p.model.parameters())
            enc = sum(x.numel() for x in p.model.image_encoder.parameters())
            rows = score(p, names)
            r = report.setdefault(name, {})
            r.update(n=len(names), params_m=round(params / 1e6, 1), encoder_params_m=round(enc / 1e6, 1),
                     fp32_mb=round(4 * params / 1e6, 1))
            for k in ("box", "point"):
                r[f"{k}_dice"] = round(float(np.mean([x["dice"] for x in rows if x["prompt"] == k])), 3)
            # per-image Dice, kept for paired comparisons with full_eval_per_image.csv
            r["per_image"] = {k: [x["dice"] for x in rows if x["prompt"] == k] for k in ("box", "point")}
            del p
            torch.cuda.empty_cache()
            print(name, {k: v for k, v in r.items() if k != "per_image"}, f"{time.time() - start:.0f}s", flush=True)
            OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
