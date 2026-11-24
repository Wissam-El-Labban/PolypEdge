"""AdaRound (Nagel et al. 2020) for 1x1 convs: learn to round each weight up or down on calibration inputs.
Run directly to time one layer and apply the go/no-go gate."""
import json
import time

import torch
import torch.nn.functional as F

from compress import GROUP, Compressor, fake_quant
from model import ROOT

GATE = "image_encoder.backbone.stages.3.op_list.1.main.point_conv.conv"


def pixels(c, name, start, stop, per_image=2048):
    """Sampled input vectors (N, C_in) of a 1x1 conv, from the FP32 model."""
    xs, g = [], torch.Generator().manual_seed(0)
    h = c.layers[name].register_forward_pre_hook(lambda _, a: xs.append(a[0].detach()))
    for im in c.calib[start:stop]:
        c.p.set_image(im)
    h.remove()
    out = []
    for x in xs:
        x = x[0].flatten(1).T
        out.append(x[torch.randperm(len(x), generator=g)[:per_image].to(x.device)])
    return torch.cat(out)


def group_scale(w, bits, group=GROUP):
    f = w.flatten(1)
    n = f.shape[1]
    p = F.pad(f, (0, -n % group)).reshape(f.shape[0], -1, group)
    s = p.abs().amax(2, keepdim=True).clamp(min=1e-12) / (2 ** (bits - 1) - 1)
    return s.expand_as(p).reshape(f.shape[0], -1)[:, :n]


def adaround(w, x, bits, iters=2000, batch=1024, lam=0.01, lr=1e-2):
    """w (out, in, 1, 1), x (N, in). Same scales and size as group quantization."""
    f, s, q = w.flatten(1), group_scale(w, bits), 2 ** (bits - 1) - 1
    floor = (f / s).floor()
    frac = (f / s - floor).clamp(0.01, 0.99)
    v = torch.logit((frac + 0.1) / 1.2).requires_grad_(True)
    with torch.enable_grad():
        y = x @ f.T
        norm = y.pow(2).mean()
        opt, g = torch.optim.Adam([v], lr), torch.Generator(x.device).manual_seed(0)
        for t in range(iters):
            i = torch.randint(len(x), (batch,), device=x.device, generator=g)
            h = (v.sigmoid() * 1.2 - 0.1).clamp(0, 1)
            wq = (floor + h).clamp(-q, q) * s
            loss = F.mse_loss(x[i] @ wq.T, y[i]) / norm
            if t > iters * 0.2:
                beta = 20 - 18 * (t - iters * 0.2) / (iters * 0.8)
                loss = loss + lam * (1 - (2 * h - 1).abs().pow(beta)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ((floor + (v.detach().sigmoid() * 1.2 - 0.1).clamp(0, 1).round()).clamp(-q, q) * s).reshape(w.shape)


def main():
    c = Compressor()
    w = c.orig[GATE + ".weight"].clone()
    fit, held = pixels(c, GATE, 0, 8), pixels(c, GATE, 8, 16)

    def err(q):
        y = held @ w.flatten(1).T
        return float(F.mse_loss(held @ q.flatten(1).T, y) / y.pow(2).mean())
    torch.cuda.synchronize()
    start = time.time()
    q = adaround(w, fit, 4)
    torch.cuda.synchronize()
    sec, base, new = time.time() - start, err(fake_quant(w, 4, GROUP)), err(q)
    r = dict(layer=GATE, seconds=round(sec, 1), group_err=base, adaround_err=new,
             reduction=1 - new / base, gate_pass=bool(sec <= 60 and new <= 0.8 * base))
    (ROOT / "results" / "adaround_gate.json").write_text(json.dumps(r, indent=1))
    print(r)


if __name__ == "__main__":
    main()
