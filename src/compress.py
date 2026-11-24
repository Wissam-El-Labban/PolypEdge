"""Simulated weight quantization of EfficientViT-SAM-L0: accuracy and size only, NOT speed."""
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate import no_model_baselines, load, score
from model import ROOT, load_predictor

GROUP = 64
ALPHAS = np.linspace(0, 1, 11)
CLIPS = np.linspace(1, 0.5, 11)  # 1.0 first: ties keep the unclipped range


def fake_quant(w, bits, group=None):
    """Symmetric quantization per output channel, or per run of `group` weights inside it."""
    f = w.flatten(1)
    n = f.shape[1]
    g = min(group or n, n)
    f = F.pad(f, (0, -n % g)).reshape(f.shape[0], -1, g)
    qmax = 2 ** (bits - 1) - 1
    s = f.abs().amax(2, keepdim=True).clamp(min=1e-12) / qmax
    return ((f / s).round() * s).reshape(w.shape[0], -1)[:, :n].reshape(w.shape)


def clip_quant(w, bits, group=GROUP, ratios=CLIPS):
    """Like fake_quant, but each group keeps the clipping ratio with the least weight MSE. Returns (weight, codes)."""
    f = w.flatten(1)
    n = f.shape[1]
    g = min(group or n, n)
    f = F.pad(f, (0, -n % g)).reshape(f.shape[0], -1, g)
    qmax = 2 ** (bits - 1) - 1
    top = f.abs().amax(2, keepdim=True).clamp(min=1e-12)
    best = None
    for ratio in ratios:
        s = top * float(ratio) / qmax
        c = (f / s).round().clamp(-qmax, qmax)
        err = ((c * s - f) ** 2).sum(2, keepdim=True)
        if best is None:
            best = [err, c, s]
        else:
            win = err < best[0]
            best = [torch.where(win, a, b) for a, b in zip((err, c, s), best)]
    _, c, s = best
    cut = lambda t: t.reshape(w.shape[0], -1)[:, :n]
    return cut(c * s).reshape(w.shape), cut(c).int()


def kmeans_quant(w, bits, iters=25):
    """1-D Lloyd clustering (Deep Compression): a codebook per output channel at 4 bits when a channel has at least
    256 weights, else one per tensor. Starts from evenly spaced and from quantile centroids; keeps the lower MSE.
    Returns (weight, codes, number of stored centroids)."""
    f = w.flatten(1)
    if bits > 4 or f.shape[1] < 256:
        f = f.reshape(1, -1)
    k, n = 2 ** bits, f.shape[1]
    so = f.sort(1).values
    pos = torch.linspace(0, 1, k, device=w.device)
    starts = (so[:, :1] + (so[:, -1:] - so[:, :1]) * pos, so[:, (pos * (n - 1)).round().long()])
    best = None
    for c in starts:
        c = c.contiguous()
        for _ in range(iters):
            i = torch.searchsorted(((c[:, 1:] + c[:, :-1]) / 2).contiguous(), f.contiguous())
            count = torch.zeros_like(c).scatter_add_(1, i, torch.ones_like(f))
            total = torch.zeros_like(c).scatter_add_(1, i, f)
            c = torch.where(count > 0, total / count.clamp(min=1), c).sort(1).values
        i = torch.searchsorted(((c[:, 1:] + c[:, :-1]) / 2).contiguous(), f.contiguous())
        q = c.gather(1, i)
        err = ((q - f) ** 2).sum(1, keepdim=True)
        if best is None:
            best = [err, q, i]
        else:
            win = err < best[0]
            best = [torch.where(win, a, b) for a, b in zip((err, q, i), best)]
    return best[1].reshape(w.shape), best[2].reshape(w.shape[0], -1).int(), c.numel()


def n_scales(w, group=None):
    n = w[0].numel()
    return w.shape[0] * (1 if group is None else -(-n // group))


def forward(layer, x, w):
    if isinstance(layer, nn.Linear):
        return F.linear(x, w)
    return F.conv2d(x, w, None, layer.stride, layer.padding, layer.dilation, layer.groups)


def scaled(w, s, bits, group):
    v = s.view(1, -1, *[1] * (w.dim() - 2))
    return fake_quant(w * v, bits, group) / v


def awq_scale(layer, x, bits, group=GROUP):
    """AWQ idea: scale salient input channels up before quantizing; keep the alpha with least output MSE.
    Returns (weight, number of stored extra scales, alpha)."""
    w = layer.weight.data
    if getattr(layer, "groups", 1) > 1:
        return fake_quant(w, bits, group), 0, 0.0
    dims = tuple(range(x.dim() - 1)) if isinstance(layer, nn.Linear) else (0, 2, 3)
    mag = x.abs().mean(dims).clamp(min=1e-5)
    ref, best = forward(layer, x, w), None
    for a in ALPHAS:
        s = mag ** float(a)
        s = s / s.mean()
        q = scaled(w, s, bits, group)
        if a == 0:
            assert torch.allclose(q, fake_quant(w, bits, group), atol=1e-6)
        mse = float(((forward(layer, x, q) - ref) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, q, 0 if a == 0 else len(s), float(a))
    return best[1:]


class Compressor:
    def __init__(self):
        self.p = load_predictor("auto")
        self.m = self.p.model
        self.orig = {k: v.clone() for k, v in self.m.state_dict().items()}
        self.layers = {n: x for n, x in self.m.named_modules() if isinstance(x, (nn.Conv2d, nn.Linear))}
        self.enc = [n for n in self.layers if n.startswith("image_encoder")]
        ev = json.loads((ROOT / "data" / "sample.json").read_text())["names"]
        cal = json.loads((ROOT / "data" / "calib.json").read_text())["names"]
        assert not set(ev) & set(cal)
        self.names, self.calib = ev, [load(n)[0] for n in cal]
        self.total = sum(x.numel() for x in self.m.parameters())
        self.awq = {}
        self.cache, self.pick = {}, {}  # quantized weights; mode chosen per (layer, bits) for "best"

    def restore(self):
        self.m.load_state_dict(self.orig)

    def capture(self, name, k=4):
        xs = []
        h = self.layers[name].register_forward_pre_hook(lambda _, a: xs.append(a[0].detach()))
        for im in self.calib[:k]:
            self.p.set_image(im)
        h.remove()
        # crops on large maps bound memory; calibration images may differ in size but inputs are 512 wide
        return torch.cat([x if x.dim() != 4 else x[..., :128, :128] for x in xs])

    def weight(self, name, bits, mode):
        """(quantized weight, MB). mode: channel | group | awq | clip | kmeans | best. AWQ: encoder only."""
        if mode == "best":
            mode = self.pick.get((name, bits), "group")
        w = self.orig[name + ".weight"]
        group, extra = (None if mode == "channel" else GROUP), 0
        if mode == "awq" and name in self.enc:
            if (name, bits) not in self.awq:  # inputs come from the FP32 model
                self.awq[name, bits] = awq_scale(self.layers[name], self.capture(name), bits)
            q, extra, _ = self.awq[name, bits]
        elif mode in ("clip", "kmeans", "adaround"):  # adaround entries are put in the cache by rounding_ada.py
            if (name, bits, mode) not in self.cache:
                self.cache[name, bits, mode] = clip_quant(w, bits) if mode == "clip" else kmeans_quant(w, bits)
            q, *rest = self.cache[name, bits, mode]
            if mode == "kmeans":
                return q, (w.numel() * bits + 32 * rest[1]) / 8e6
        else:
            q = fake_quant(w, bits, group)
        return q, (w.numel() * bits + 32 * (n_scales(w, group) + extra)) / 8e6

    def apply(self, plan):
        """plan: {layer: (bits, mode)}; layers left out stay FP32. Returns total size in MB."""
        self.restore()
        new = {n: self.weight(n, *v) for n, v in plan.items()}
        mb = 4 * self.total / 1e6
        for n, (q, size) in new.items():
            self.layers[n].weight.data.copy_(q)
            mb += size - 4 * q.numel() / 1e6
        return mb

    def features(self, start=0, stop=8):
        out = []
        for im in self.calib[start:stop]:
            self.p.set_image(im)
            out.append(self.p.features.flatten())
        return out

    def sensitivity(self, options):
        self.restore()
        ref, rows = self.features(), {}
        for n in self.enc:
            for opt in options:
                q, mb = self.weight(n, *opt)
                self.layers[n].weight.data.copy_(q)
                cos = np.mean([float(F.cosine_similarity(a, b, 0)) for a, b in zip(ref, self.features())])
                self.layers[n].weight.data.copy_(self.orig[n + ".weight"])
                rows[n, opt] = (max(0.0, 1 - cos), mb)
            rows[n, None] = (0.0, 4 * self.orig[n + ".weight"].numel() / 1e6)
        return rows

    def search(self, sens, options, budget):
        """Greedy mixed precision: start at the lowest bits, promote the best error drop per MB."""
        ladder = [*options, None]
        plan = {n: 0 for n in self.enc}
        dec = {n: (8, "group") for n in self.layers if n not in plan}

        def build():
            return {**{n: ladder[i] for n, i in plan.items() if ladder[i]}, **dec}
        size = self.apply(build())
        while True:
            best = None
            for n, i in plan.items():
                for j in range(i + 1, len(ladder)):
                    (e0, m0), (e1, m1) = sens[n, ladder[i]], sens[n, ladder[j]]
                    if m1 > m0 and e0 > e1 and size + m1 - m0 <= budget:
                        gain = (e0 - e1) / (m1 - m0)
                        if best is None or gain > best[0]:
                            best = (gain, n, j, m1 - m0)
            if best is None:
                return build()
            plan[best[1]] = best[2]
            size += best[3]


def plot(rows, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = {"Plain per-channel": ("W8 channel", "W4 channel"), "Group": ("W8 group", "W4 group"),
              "Group + AWQ scaling": ("W8 awq", "W4 awq"),
              "Mixed 4/8/32 + AWQ": tuple(f"Mixed {b}MB" for b in (25, 35, 45, 60)),
              "Mixed 4/8/32, no AWQ": tuple(f"Mixed {b}MB no AWQ" for b in (25, 35, 45, 60))}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for ax, k, refs in zip(axes, ("box_dice", "point_dice"), (("box_fill", "ellipse_fill"), ("full_image",))):
        for (label, cfg), color, mk in zip(series.items(), ("#767676", "#D55E00", "#0072B2", "#009E73", "#CC79A7"), "xs^oD"):
            r = sorted((x for x in rows if x["config"] in cfg), key=lambda x: x["weight_mb"])
            ax.plot([x["weight_mb"] for x in r], [x[k] for x in r], color=color, marker=mk, label=label)
        ax.axhline(rows[0][k], color="black", ls="--", lw=1, label="FP32, 139 MB")
        for q in refs:
            ax.axhline(base[q], color="black", ls=":", lw=1)
            ax.text(62, base[q] + .004, q.replace("_", " ") + ", no model", ha="right", fontsize=7)
        ax.set(xlabel="Weights (MB)", ylabel=k.replace("_", " ").title())
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, .08))
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "compression.pdf")
    fig.savefig(ROOT / "results" / "compression.png", dpi=130)


def main():
    c = Compressor()
    print("no-model baselines", no_model_baselines(c.names), flush=True)
    rows, base = [], {}
    # Finished rows survive an interruption; a change to the code or image lists starts a new file.
    h = hashlib.sha256()
    for f in (*sorted(Path(__file__).parent.glob("*.py")), ROOT / "data" / "sample.json", ROOT / "data" / "calib.json"):
        h.update(f.read_bytes())
    ckpt = ROOT / "results" / f"compression_partial_{h.hexdigest()[:10]}.jsonl"
    done = {}
    if ckpt.exists():
        done = {x["config"]: x for x in map(json.loads, ckpt.read_text().splitlines())}

    def run(tag, plan):
        if tag in done and tag != "FP32 again" and rows:  # FP32 is always rerun: the diffs need its scores
            rows.append(done[tag])
            print("resumed", done[tag], flush=True)
            return
        start, rng = time.time(), np.random.default_rng(0)
        mb = c.apply(plan)
        s = score(c.p, c.names)
        d = {k: np.array([x["dice"] for x in s if x["prompt"] == k]) for k in ("box", "point")}
        base.update(d if not rows else {})
        row = dict(config=tag, weight_mb=round(mb, 1), box_dice=round(float(d["box"].mean()), 3),
                   point_dice=round(float(d["point"].mean()), 3))
        for k in d:  # paired bootstrap of the change from FP32
            diff = d[k] - base[k]
            b = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
            row[f"{k}_diff_lo"], row[f"{k}_diff_hi"] = (round(float(v), 3) for v in np.percentile(b, [2.5, 97.5]))
        rows.append(row)
        if tag not in done:
            with open(ckpt, "a") as f:
                f.write(json.dumps(row) + "\n")
        print(row, f"{time.time() - start:.0f}s", flush=True)

    run("FP32", {})
    for bits in (8, 4):
        for mode in ("channel", "group", "awq"):
            run(f"W{bits} {mode}", {n: (bits, mode) for n in c.layers})
    opts = [(4, "awq"), (8, "awq")]
    sens = c.sensitivity(opts)
    with open(ROOT / "results" / "sensitivity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "bits", "one_minus_cos", "mb"])
        w.writerows([n, o[0], round(e, 5), round(mb, 4)] for (n, o), (e, mb) in sens.items() if o)
    for budget in (25, 35, 45, 60):
        plan = c.search(sens, opts, budget)
        print(budget, {b: sum(n in plan and plan[n][0] == b for n in c.enc) for b in (4, 8)}, flush=True)
        run(f"Mixed {budget}MB", plan)
    opts = [(4, "group"), (8, "group")]  # ablation: same search without AWQ scaling
    sens = c.sensitivity(opts)
    for budget in (25, 35, 45, 60):
        run(f"Mixed {budget}MB no AWQ", c.search(sens, opts, budget))
    run("FP32 again", {})
    assert rows[-1]["point_dice"] == rows[0]["point_dice"]
    with open(ROOT / "results" / "compression.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows[:-1])
    b = no_model_baselines(c.names)
    plot(rows[:-1], b)
    with open(ROOT / "results" / "baselines.json", "w") as f:
        json.dump(b, f, indent=1)


if __name__ == "__main__":
    main()
