"""AdaRound on the 10 most 4-bit-sensitive layers, in the mixed search. Other layers use group or 'best' rounding.
Also writes a no-model click baseline: a disc at the click, radius chosen on calibration masks."""
import csv
import json
import time

import numpy as np

from adaround import adaround, pixels
from compress import Compressor
from evaluate import dice_iou, load, prompts_from_mask, score
from model import ROOT
from rounding import MODES, boot, heldout_error

BUDGETS = (25, 30, 35)  # 35 is extra to the approved plan, to compare with the working size
OUT = ROOT / "results"


def disc_dice(names, r):
    out = []
    for n in names:
        _, gt = load(n)
        (x, y), _ = prompts_from_mask(gt)
        h, w = gt.shape
        yy, xx = np.mgrid[:h, :w]
        out.append(dice_iou((xx - x) ** 2 + (yy - y) ** 2 <= (r * min(h, w)) ** 2, gt)[0])
    return np.array(out, float)


def main():
    c, start = Compressor(), time.time()
    cal = json.loads((ROOT / "data" / "calib.json").read_text())["names"]
    radius = float(max(np.arange(.05, .5, .03), key=lambda r: disc_dice(cal, r).mean()))
    disc = disc_dice(c.names, radius)
    sens = {m: c.sensitivity([(4, m), (8, m)]) for m in MODES}
    for n in c.enc:
        for b in (4, 8):
            c.pick[n, b] = min(MODES, key=lambda m: sens[m][n, (b, m)][0])
    base_pick = dict(c.pick)
    top = sorted(c.enc, key=lambda n: -sens["group"][n, (4, "group")][0])[:10]
    assert all(c.layers[n].kernel_size == (1, 1) and c.layers[n].groups == 1 for n in top)
    c.restore()  # fit every layer on FP32 inputs
    for n in top:
        c.cache[n, 4, "adaround"] = (adaround(c.orig[n + ".weight"], pixels(c, n, 0, 8), 4),)
    print("10 layers fitted", f"{time.time() - start:.0f}s", top, flush=True)

    plans = {}
    for arm, pick in (("group", {(n, b): "group" for n in c.enc for b in (4, 8)}), ("best", base_pick)):
        for ada in (False, True):
            c.pick = dict(pick)
            if ada:
                c.pick.update({(n, 4): "adaround" for n in top})
            opts = [(4, "best"), (8, "best")]
            s = c.sensitivity(opts)
            for b in BUDGETS:
                plans[f"Mixed {b}MB {arm}{'+ada' if ada else ''}"] = (dict(c.pick), c.search(s, opts, b))
            if ada:
                for n in top:
                    print(arm, n[15:], "W4 feature error", round(s[n, (4, "best")][0], 4), "group was",
                          round(sens["group"][n, (4, "group")][0], 4), flush=True)
    c.restore()
    ref, info = c.features(8, 16), {}
    for tag, (pick, plan) in plans.items():
        c.pick = pick
        mb = c.apply(plan)
        info[tag] = (round(mb, 1), round(heldout_error(c, ref), 5), sum(plan.get(n, (0,))[0] == 4 for n in top))

    def dice(plan):
        c.apply(plan)
        s = score(c.p, c.names)
        return {k: np.array([x["dice"] for x in s if x["prompt"] == k]) for k in ("box", "point")}
    fp, got, rows = dice({}), {}, []
    for tag, (pick, plan) in plans.items():
        c.pick = pick
        d = got[tag] = dice(plan)
        ref_d = got[tag.replace("+ada", "")]
        row = dict(config=tag, weight_mb=info[tag][0], heldout_err=info[tag][1], top10_at_4bit=info[tag][2])
        for k in d:
            row[f"{k}_dice"] = round(float(d[k].mean()), 3)
            row[f"{k}_vs_fp32_lo"], row[f"{k}_vs_fp32_hi"] = boot(d[k] - fp[k], np.random.default_rng(0))
            row[f"{k}_vs_noada_lo"], row[f"{k}_vs_noada_hi"] = boot(d[k] - ref_d[k], np.random.default_rng(0))
        rows.append(row)
        print(row, flush=True)
    with open(OUT / "adaround.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    again = dice({})
    assert all((again[k] == fp[k]).all() for k in fp)
    r = dict(radius_frac_of_short_side=round(radius, 2), disc_point_dice=round(float(disc.mean()), 3),
             fp32_point_dice=round(float(fp["point"].mean()), 3),
             fp32_minus_disc_ci=boot(fp["point"] - disc, np.random.default_rng(0)))
    (OUT / "click_baseline.json").write_text(json.dumps(r, indent=1))
    print(r, f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
