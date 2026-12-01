"""Quantization-aware training with distillation at 25 MB (time-boxed).
Student: L0 under the exact Mixed-25MB plan of models/mixed25.pedge, weights fake-quantized with a straight-through
estimator (4/8-bit, groups of 64). Teacher: frozen FP32 L0. Loss: encoder-feature MSE + mask-logit BCE to the teacher's
masks; ground-truth masks are used only to place the box and point prompts, never as targets.
Split: the 934 images outside calib.json and sample.json, shuffled (seed 0) into 467 train / 467 test. 50 of the train
images are a validation set used to pick the best epoch. The result is a real file, models/qat25.pedge."""
import csv
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P

from compress import GROUP, fake_quant
from evaluate import DATA, load, prompts_from_mask, score
from export import MAGIC, MODELS, load_packed, read, save
from model import ROOT, load_predictor
from rounding import boot

OUT = ROOT / "results"
EPOCHS, MAX_MIN, LR, BATCH = 8, 15, 5e-5, 4


class FakeQuant(nn.Module):
    def __init__(self, bits):
        super().__init__()
        self.bits = bits

    def forward(self, w):
        return w + (fake_quant(w, self.bits, GROUP) - w).detach()


def plan_of(path):
    raw = path.read_bytes()
    assert raw[:6] == MAGIC
    n = struct.unpack("<I", raw[6:10])[0]
    return {e["name"][:-7]: (e["bits"], "group") for e in json.loads(raw[10:10 + n]) if "bits" in e}


def split():
    cal = set(json.loads((ROOT / "data" / "calib.json").read_text())["names"])
    old = set(json.loads((ROOT / "data" / "sample.json").read_text())["names"])
    names = sorted(n for n in os.listdir(DATA / "images") if n.endswith(".jpg") and n not in cal | old)
    assert len(names) == 934, len(names)
    order = np.random.default_rng(0).permutation(len(names))
    train, test = sorted(names[i] for i in order[:467]), sorted(names[i] for i in order[467:])
    assert not set(train) & set(test) and not (set(train) | set(test)) & (cal | old)
    return train, test


def to_1024(xy, shape):
    s = 1024 / max(shape)
    nh, nw = int(shape[0] * s + .5), int(shape[1] * s + .5)
    return np.array(xy, float).reshape(-1, 2) * [nw / shape[1], nh / shape[0]]


def prepare(m, names):
    xs, pts, boxes = [], [], []
    for n in names:
        image, gt = load(n)
        pt, box = prompts_from_mask(gt)
        xs.append(m.transform(image))
        pts.append(to_1024(pt, gt.shape))
        boxes.append(to_1024(box, gt.shape).reshape(4))
    return (torch.stack(xs), torch.tensor(np.stack(pts), dtype=torch.float32),
            torch.tensor(np.stack(boxes), dtype=torch.float32))


def masks(m, emb, pts, boxes):
    """Low-res mask logits for the point and the box prompt of each image (decoder run per image)."""
    out = []
    for i in range(emb.shape[0]):
        for kw in ({"points": (pts[i:i + 1], torch.ones(1, 1, device=emb.device)), "boxes": None},
                   {"points": None, "boxes": boxes[i:i + 1]}):
            sp, de = m.prompt_encoder(masks=None, **kw)
            low, _ = m.mask_decoder(image_embeddings=emb[i:i + 1], image_pe=m.prompt_encoder.get_dense_pe(),
                                    sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=False)
            out.append(low)
    return torch.cat(out)


def loss_fn(student, teacher, x, pts, boxes):
    # FP32 throughout: fp16 autocast overflowed to NaN within the first epoch (T4 has no fast bf16)
    with torch.no_grad():
        te = teacher.image_encoder(x)
        tm = masks(teacher, te, pts, boxes)
    se = student.image_encoder(x)
    sm = masks(student, se, pts, boxes)
    feat = F.mse_loss(se, te) / te.var()
    mask = F.binary_cross_entropy_with_logits(sm, torch.sigmoid(tm))
    return feat, mask


def main():
    start = time.time()
    torch.manual_seed(0)
    train, test = split()
    plan = plan_of(MODELS / "mixed25.pedge")
    teacher = load_predictor("cuda").model.eval()
    sp = load_predictor("cuda")
    student = sp.model.eval()  # BatchNorm stays in eval mode: batch of 4 is too small for its statistics
    layers = dict(student.named_modules())
    for name, (bits, _) in plan.items():
        P.register_parametrization(layers[name], "weight", FakeQuant(bits))
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    for n, p_ in student.named_parameters():
        p_.requires_grad_(n.startswith("image_encoder"))
    params = [p_ for p_ in student.parameters() if p_.requires_grad]

    x_all, pt_all, box_all = prepare(student, train)
    val = slice(len(train) - 50, len(train))
    fit = np.arange(len(train) - 50)
    print(f"plan {len(plan)} layers; train {len(fit)} / val 50 / test {len(test)}; data {time.time() - start:.0f}s",
          flush=True)

    def val_loss():
        with torch.no_grad():
            tot = []
            for i in range(val.start, val.stop, BATCH):
                j = slice(i, min(i + BATCH, val.stop))
                f, mk = loss_fn(student, teacher, x_all[j].cuda(), pt_all[j].cuda(), box_all[j].cuda())
                tot.append(float(f + mk))
            return float(np.mean(tot))

    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    steps = EPOCHS * math.ceil(len(fit) / BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / steps, 1))))
    skipped = 0
    log =[dict(epoch=0, val_loss=round(val_loss(), 5))]
    best = (log[0]["val_loss"], {k: v.detach().clone() for k, v in student.state_dict().items()}, 0)
    print(log[-1], flush=True)
    rng = np.random.default_rng(0)
    for epoch in range(1, EPOCHS + 1):
        order, fl, ml = rng.permutation(fit), [], []
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            x = x_all[idx].cuda()
            pts, boxes = pt_all[idx].cuda(), box_all[idx].cuda()
            f, mk = loss_fn(student, teacher, x, pts, boxes)
            opt.zero_grad(set_to_none=True)
            sched.step()
            if not torch.isfinite(f + mk):
                skipped += 1
                continue
            (f + mk).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            fl.append(float(f))
            ml.append(float(mk))
        log.append(dict(epoch=epoch, feat_loss=round(float(np.mean(fl)), 5), mask_loss=round(float(np.mean(ml)), 5),
                        val_loss=round(val_loss(), 5), skipped_batches=skipped, minutes=round((time.time() - start) / 60, 1)))
        print(log[-1], flush=True)
        if log[-1]["val_loss"] < best[0]:
            best = (log[-1]["val_loss"], {k: v.detach().clone() for k, v in student.state_dict().items()}, epoch)
        if time.time() - start > MAX_MIN * 60:
            print("time box reached", flush=True)
            break

    # Write the best epoch as a real 25 MB file: latent FP32 weights, quantized by the same code as export.py.
    student.load_state_dict(best[1])
    fq = {n + ".weight": layers[n].weight.detach().clone() for n in plan}  # what the student computed with
    for name in plan:
        P.remove_parametrizations(layers[name], "weight", leave_parametrized=False)
    path = MODELS / "qat25.pedge"
    save(path, student.state_dict(), plan)
    mb = path.stat().st_size / 1e6
    assert mb <= 25.2, mb
    got = read(path)
    worst = max(float((got[k].float() - v.cpu().float()).abs().max()) for k, v in fq.items())
    assert worst <= 1e-6, worst
    print(f"wrote {path.name}: {mb:.2f} MB, best epoch {best[2]}, max weight diff {worst:g}", flush=True)
    del student, teacher, sp
    torch.cuda.empty_cache()

    # Held-out test: FP32, post-training mixed25 and QAT mixed25, same 467 images and prompts.
    d = {}
    for tag, make in (("FP32", lambda: load_predictor("cuda")),
                      ("PTQ Mixed 25MB", lambda: load_packed(MODELS / "mixed25.pedge", "cuda")),
                      ("QAT Mixed 25MB", lambda: load_packed(path, "cuda"))):
        s = score(make(), test)
        d[tag] = {k: np.array([x["dice"] for x in s if x["prompt"] == k]) for k in ("box", "point")}
        print(tag, {k: round(float(v.mean()), 3) for k, v in d[tag].items()}, flush=True)
    rows = []
    for tag, v in d.items():
        row = dict(config=tag, n=len(test))
        for k in ("box", "point"):
            row[f"{k}_dice"] = round(float(v[k].mean()), 3)
            for ref in ("FP32", "PTQ Mixed 25MB"):
                lo, hi = boot(v[k] - d[ref][k], np.random.default_rng(0))
                row[f"{k}_vs_{ref.split()[0].lower()}_ci"] = [lo, hi]
        rows.append(row)
    report = dict(setup=dict(train=len(fit), val=50, test=len(test), epochs_run=len(log) - 1, best_epoch=best[2],
                             lr=LR, batch=BATCH, file_mb=round(mb, 2), plan_layers=len(plan),
                             minutes=round((time.time() - start) / 60, 1)),
                  log=log, results=rows)
    (OUT / "qat.json").write_text(json.dumps(report, indent=1))
    with open(OUT / "qat_test_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", *[f"{t}|{k}" for t in d for k in ("box", "point")]])
        for i, n in enumerate(test):
            w.writerow([n, *[d[t][k][i] for t in d for k in ("box", "point")]])
    print("done", f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
