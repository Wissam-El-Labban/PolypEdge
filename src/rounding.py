"""Do better rounding levels (clipping, k-means) help mixed precision? Simulated: accuracy and size, NOT speed."""
import csv
import json
import time

import numpy as np
import torch.nn.functional as F

from compress import Compressor
from evaluate import score
from huffman import layer_mb
from model import ROOT

MODES = ("group", "clip", "kmeans")
BUDGETS = (25, 30, 35)
OUT = ROOT / "results"


def heldout_error(c, ref):
    return float(np.mean([max(0.0, 1 - float(F.cosine_similarity(a, b, 0))) for a, b in zip(ref, c.features(8, 16))]))


def boot(d, rng):
    b = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    return [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]


def mixed_plans(c):
    """{arm: {budget: plan}} and the per-layer sensitivity rows of each arm (calibration images 0-7 only)."""
    plans, sens = {}, {}
    for arm in (*MODES, "best"):
        opts = [(4, arm), (8, arm)]
        if arm == "best":
            for n in c.enc:
                for b in (4, 8):
                    c.pick[n, b] = min(MODES, key=lambda m: sens[m][n, (b, m)][0])
        sens[arm] = c.sensitivity(opts)
        plans[arm] = {b: c.search(sens[arm], opts, b) for b in BUDGETS}
    return plans, sens


def huffman_mb(c, plan):
    mb = 4 * c.total / 1e6
    for n, (bits, mode) in plan.items():
        w = c.orig[n + ".weight"]
        if mode == "best":
            mode = c.pick.get((n, bits), "group")
        mb += layer_mb(w, bits, mode) - 4 * w.numel() / 1e6
    return mb


def main():
    c = Compressor()
    assert len(c.calib) == 16
    start = time.time()
    plans, _ = mixed_plans(c)
    configs = {f"W{b} {m}": {n: (b, m) for n in c.layers} for b in (8, 4) for m in MODES}
    configs.update({f"Mixed {b}MB {arm}": plans[arm][b] for b in BUDGETS for arm in plans})

    # Stage 1: held-out calibration error only. The winner is written down before any evaluation image is scored.
    c.restore()
    ref, info = c.features(8, 16), {}
    for tag, plan in configs.items():
        mb = c.apply(plan)
        if tag.startswith("Mixed"):
            assert mb <= int(tag.split()[1][:-2]) + 1e-6, (tag, mb)
        info[tag] = dict(weight_mb=round(mb, 1), huffman_mb=round(huffman_mb(c, plan), 1),
                         heldout_err=round(heldout_error(c, ref), 5))
    winners = {b: min(plans, key=lambda a: info[f"Mixed {b}MB {a}"]["heldout_err"]) for b in BUDGETS}
    picks = {m: sum(v == m for v in c.pick.values()) for m in MODES}
    (OUT / "rounding_selection.json").write_text(json.dumps(
        dict(chosen_on="calib 8-15 feature error", winners=winners, best_picks=picks, configs=info), indent=1))
    print("winners by held-out calibration error:", winners, "best picks:", picks, f"{time.time() - start:.0f}s", flush=True)

    # Stage 2: score.
    def dice(plan):
        c.apply(plan)
        s = score(c.p, c.names)
        return {k: np.array([x["dice"] for x in s if x["prompt"] == k]) for k in ("box", "point")}

    fp, group, rows = dice({}), {}, []
    print("FP32", {k: round(float(v.mean()), 3) for k, v in fp.items()}, flush=True)
    for tag, plan in configs.items():
        d = dice(plan)
        kind, arm = tag.rsplit(" ", 1)
        if arm == "group":
            group[kind] = d
        row = dict(config=tag, **info[tag])
        for k in d:
            row[f"{k}_dice"] = round(float(d[k].mean()), 3)
            for name, base in (("fp32", fp), ("group", group[kind])):
                row[f"{k}_vs_{name}_lo"], row[f"{k}_vs_{name}_hi"] = boot(d[k] - base[k], np.random.default_rng(0))
        rows.append(row)
        with open(OUT / "rounding.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(row, flush=True)
    again = dice({})
    assert all((again[k] == fp[k]).all() for k in fp)
    print("FP32 unchanged", f"{time.time() - start:.0f}s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, k in zip(axes, ("box", "point")):
        for arm, color, mk in zip(plans, ("#767676", "#D55E00", "#0072B2", "#009E73"), "xs^o"):
            ax.plot(BUDGETS, [next(r for r in rows if r["config"] == f"Mixed {b}MB {arm}")[f"{k}_dice"] for b in BUDGETS],
                    color=color, marker=mk, label=arm)
        ax.axhline(fp[k].mean(), color="black", ls="--", lw=1, label="FP32, 139 MB")
        ax.set(xlabel="Weight budget (MB)", ylabel=f"{k.title()} Dice")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "rounding.png", dpi=130)


if __name__ == "__main__":
    main()
