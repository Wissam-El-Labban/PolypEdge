"""Score FP32, the main compressed models and the no-model baselines on all of Kvasir-SEG except the 16 calibration
images. 'new' = images outside the 50 used in earlier experiments. Simulated quantization: accuracy and size only."""
import csv
import json
import time

import numpy as np

from compress import Compressor
from evaluate import dice_iou, load, prompts_from_mask, score
from get_data import list_names
from model import ROOT
from rounding import boot

OUT = ROOT / "results"


def fetch(rev, repo):
    from huggingface_hub import snapshot_download
    for attempt in range(5):
        try:
            return snapshot_download(repo, repo_type="dataset", revision=rev, max_workers=8,
                                     allow_patterns=["Kvasir-SEG/images/*", "Kvasir-SEG/masks/*"],
                                     local_dir=ROOT / "data" / "kvasir-seg")
        except Exception as e:
            print("retry", attempt, repr(e)[:150], flush=True)
            time.sleep(20)
    raise SystemExit("download failed")


def baselines(names, radius):
    r = {"box": {"box fill": [], "ellipse fill": []}, "point": {"disc at click": []}}
    for n in names:
        _, gt = load(n)
        (x, y), (x0, y0, x1, y1) = prompts_from_mask(gt)
        h, w = gt.shape
        yy, xx = np.mgrid[:h, :w]
        fill = np.zeros(gt.shape, bool)
        fill[y0:y1, x0:x1] = True
        ell = ((xx - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2 + ((yy - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2 <= 1
        r["box"]["box fill"].append(dice_iou(fill, gt)[0])
        r["box"]["ellipse fill"].append(dice_iou(ell, gt)[0])
        r["point"]["disc at click"].append(dice_iou((xx - x) ** 2 + (yy - y) ** 2 <= (radius * min(h, w)) ** 2, gt)[0])
    return {k: {a: np.array(b, float) for a, b in v.items()} for k, v in r.items()}


def main():
    start = time.time()
    sample = json.loads((ROOT / "data" / "sample.json").read_text())
    cal = set(json.loads((ROOT / "data" / "calib.json").read_text())["names"])
    fetch(sample["revision"], sample["repo"])
    allnames = list_names(sample["revision"])
    names = [n for n in allnames if n not in cal]
    old = np.array([n in set(sample["names"]) for n in names])
    assert len(allnames) == 1000 and len(names) == 984 and old.sum() == 50
    print("data ready", f"{time.time() - start:.0f}s", flush=True)
    radius = json.loads((OUT / "click_baseline.json").read_text())["radius_frac_of_short_side"]
    base = baselines(names, radius)
    print("baselines done", f"{time.time() - start:.0f}s", flush=True)

    c = Compressor()
    plans = {"FP32": {}, "W8 group": {n: (8, "group") for n in c.layers}}
    for arm, budgets in (("group", (25, 30, 35, 45, 60)), ("awq", (25, 35, 45, 60))):
        opts = [(4, arm), (8, arm)]
        s = c.sensitivity(opts)
        plans.update({f"Mixed {b}MB {arm}": c.search(s, opts, b) for b in budgets})
    subsets = {"all": np.ones(len(names), bool), "old50": old, "new": ~old}
    got, rows, per_image = {}, [], []

    def add(tag, mb, d):
        for sub, m in subsets.items():
            row = dict(config=tag, weight_mb=mb, subset=sub, n=int(m.sum()))
            for k in ("box", "point"):
                v = d.get(k)
                row[f"{k}_dice"] = "" if v is None else round(float(v[m].mean()), 3)
                refs = {"fp32": got["FP32"][k], "best_baseline": max(base[k].values(), key=lambda b: b[m].mean())}
                for r, ref in refs.items():
                    lo, hi = ("", "") if v is None else boot(v[m] - ref[m], np.random.default_rng(0))
                    row[f"{k}_vs_{r}_lo"], row[f"{k}_vs_{r}_hi"] = lo, hi
                arm = tag.rsplit(" ", 1)
                pair = got.get(f"{arm[0]} group") if arm[-1] == "awq" else None
                lo, hi = boot(v[m] - pair[k][m], np.random.default_rng(0)) if pair else ("", "")
                row[f"{k}_awq_vs_group_lo"], row[f"{k}_awq_vs_group_hi"] = lo, hi
            rows.append(row)

    for tag, plan in plans.items():
        t, mb = time.time(), round(c.apply(plan), 1)
        s = score(c.p, names)
        got[tag] = {k: np.array([x["dice"] for x in s if x["prompt"] == k]) for k in ("box", "point")}
        per_image += [dict(config=tag, name=x["name"], prompt=x["prompt"], dice=x["dice"], iou=x["iou"]) for x in s]
        add(tag, mb, got[tag])
        print(rows[-1], f"{time.time() - t:.0f}s, total {time.time() - start:.0f}s", flush=True)
        with open(OUT / "full_eval.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    for k, v in base.items():
        for tag, d in v.items():
            add(tag, 0, {k: d})
    for path, data in (("full_eval.csv", rows), ("full_eval_per_image.csv", per_image)):
        with open(OUT / path, "w", newline="") as f:
            w = csv.DictWriter(f, data[0].keys())
            w.writeheader()
            w.writerows(data)
    print("done", f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
