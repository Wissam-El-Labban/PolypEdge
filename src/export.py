"""Write the models as real files (codes bit-packed, optionally Huffman coded) and load them back.
Run directly to build models/*.pedge and check them. Weights are unpacked to FP32 to run: smaller file, not faster.

File layout: b"PEDGE1", uint32 header length, JSON header, then raw little-endian buffers. No pickle."""
import json
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from compress import GROUP, Compressor, clip_quant
from huffman import code_lengths, histogram
from model import ROOT, EfficientViTSamPredictor, create_efficientvit_sam_model, pick_device

MODELS = ROOT / "models"
MAGIC = b"PEDGE1"
BLOCK = 1024  # symbols per independently decodable Huffman block
MAXLEN = 16


def scales(w, bits):
    """Same scale as fake_quant: one per run of GROUP weights inside each output channel."""
    f = w.flatten(1)
    n = f.shape[1]
    g = min(GROUP, n)
    f = F.pad(f, (0, -n % g)).reshape(f.shape[0], -1, g)
    return f.abs().amax(2).clamp(min=1e-12) / (2 ** (bits - 1) - 1)


def rebuild(codes, s, shape):
    """codes (out, n) ints and scales (out, groups) -> FP32 weight."""
    g = min(GROUP, codes.shape[1])
    s = np.repeat(s, g, axis=1)[:, :codes.shape[1]]
    return (codes.astype(np.float32) * s).reshape(shape)


def pack(codes, bits):
    if bits == 8:
        return codes.astype(np.int8).tobytes()
    c = (codes.ravel() + 8).astype(np.uint8)
    c = np.append(c, np.zeros(len(c) % 2, np.uint8))
    return (c[::2] << 4 | c[1::2]).tobytes()


def unpack(buf, bits, count):
    b = np.frombuffer(buf, np.uint8)
    if bits == 8:
        return b.view(np.int8)[:count].astype(np.int32)
    return np.stack([b >> 4, b & 15], 1).ravel()[:count].astype(np.int32) - 8


def limited_lengths(freq):
    while True:
        n = code_lengths(freq)
        if max(n.values()) <= MAXLEN:
            return n
        freq = {s: f // 2 + 1 for s, f in freq.items()}


def canonical_codes(lengths):
    out, code, prev = {}, 0, 0
    for s, n in sorted(lengths.items(), key=lambda t: (t[1], t[0])):
        code <<= n - prev
        out[s] = code
        code, prev = code + 1, n
    return out


def huff_encode(codes, bits):
    """-> (256 or 16 code lengths, block start bits relative to this layer, packed bits)."""
    x, off = codes.ravel(), 2 ** (bits - 1)
    lens = limited_lengths(histogram(torch.from_numpy(x)))
    table = canonical_codes(lens)
    ln, cw = np.zeros(2 * off, np.uint8), np.zeros(2 * off, np.uint32)
    for s, n in lens.items():
        ln[s + off], cw[s + off] = n, table[s]
    n, c = ln[x + off].astype(np.int64), cw[x + off]
    ends = np.cumsum(n)
    start = ends - n
    total = int(ends[-1])
    stream = np.zeros(total, np.uint8)
    for k in range(MAXLEN):  # k-th bit of each code word, most significant first
        m = n > k
        stream[start[m] + k] = (c[m] >> (n[m] - 1 - k)) & 1
    return ln, start[::BLOCK].astype(np.uint32), np.packbits(stream)


def huff_decode(items):
    """items: list of (lengths, block starts, bytes, bits, count). All blocks of all layers decode in parallel."""
    syms, lens, data, pos, layer, left = [], [], [], [], [], []
    base = 0
    for i, (ln, starts, raw, bits, count) in enumerate(items):
        off = 2 ** (bits - 1)
        sy, sl = np.zeros(1 << MAXLEN, np.int16), np.zeros(1 << MAXLEN, np.uint8)
        used = {int(s) - off: int(ln[s]) for s in np.nonzero(ln)[0]}
        for s, c in canonical_codes(used).items():
            a, b = c << (MAXLEN - used[s]), (c + 1) << (MAXLEN - used[s])
            sy[a:b], sl[a:b] = s, used[s]
        syms.append(sy)
        lens.append(sl)
        data.append(np.append(raw, np.zeros(4, np.uint8)))
        pos.append(starts.astype(np.int64) + 8 * base)
        base += len(raw) + 4
        layer.append(np.full(len(starts), i, np.int64))
        left.append(np.minimum(BLOCK, count - BLOCK * np.arange(len(starts))))
    syms, lens, data = np.concatenate(syms), np.concatenate(lens), np.concatenate(data).astype(np.int64)
    pos, layer, left = np.concatenate(pos), np.concatenate(layer) << MAXLEN, np.concatenate(left)
    out = np.zeros((len(pos), BLOCK), np.int16)
    for t in range(BLOCK):
        m = np.nonzero(left > t)[0]
        p = pos[m]
        i = p >> 3
        key = layer[m] + ((((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]) >> (8 - (p & 7))) & 0xFFFF)
        out[m, t] = syms[key]
        pos[m] = p + lens[key]
    flat, k = [], 0
    for _, starts, _, _, count in items:
        flat.append(out[k:k + len(starts)].ravel()[:count].astype(np.int32))
        k += len(starts)
    return flat


def save(path, state, plan, huffman=False):
    """state: state_dict; quantize on the device the simulation used (CPU and GPU round a few exact ties apart). plan: {layer: (bits, "group")}. Other tensors are stored as they are."""
    head, blobs = [], []

    def add(b):
        blobs.append(b)
        return len(b)
    for name, t in state.items():
        layer = name[:-7] if name.endswith(".weight") else None
        e = dict(name=name, shape=list(t.shape), dtype=str(t.dtype).split(".")[1])
        if layer in plan:
            bits, mode = plan[layer]
            assert mode == "group"
            codes, s = clip_quant(t, bits, GROUP, (1.0,))[1].cpu().numpy(), scales(t, bits).cpu()
            e.update(bits=bits, huffman=huffman, parts=[add(s.numpy().astype("<f4").tobytes())])
            if huffman:
                e["parts"] += [add(a.tobytes()) for a in huff_encode(codes, bits)]
            else:
                e["parts"].append(add(pack(codes, bits)))
        else:
            e["parts"] = [add(t.cpu().contiguous().numpy().tobytes())]
        head.append(e)
    h = json.dumps(head, separators=(",", ":")).encode()
    path.parent.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(h)) + h + b"".join(blobs))


def read(path):
    """-> state_dict, using only the file."""
    raw = path.read_bytes()
    assert raw[:6] == MAGIC, path
    n = struct.unpack("<I", raw[6:10])[0]
    pos, state, pending = 10 + n, {}, []
    for e in json.loads(raw[10:10 + n]):
        parts = []
        for size in e["parts"]:
            parts.append(raw[pos:pos + size])
            pos += size
        if "bits" not in e:
            state[e["name"]] = torch.from_numpy(np.frombuffer(parts[0], e["dtype"]).reshape(e["shape"]).copy())
            continue
        state[e["name"]] = None  # keeps order
        count = int(np.prod(e["shape"]))
        s = np.frombuffer(parts[0], "<f4").reshape(e["shape"][0], -1)
        if e["huffman"]:
            item = (np.frombuffer(parts[1], np.uint8), np.frombuffer(parts[2], np.uint32),
                    np.frombuffer(parts[3], np.uint8), e["bits"], count)
            pending.append((e, s, item))
        else:
            codes = unpack(parts[1], e["bits"], count).reshape(e["shape"][0], -1)
            state[e["name"]] = torch.from_numpy(rebuild(codes, s, e["shape"]))
    if pending:
        for (e, s, _), codes in zip(pending, huff_decode([p[2] for p in pending])):
            state[e["name"]] = torch.from_numpy(rebuild(codes.reshape(e["shape"][0], -1), s, e["shape"]))
    assert pos == len(raw), "trailing bytes"
    return state


def load_packed(path, device="auto"):
    """Predictor built from a .pedge file alone; the original checkpoint is not needed."""
    model = create_efficientvit_sam_model("efficientvit-sam-l0", False)
    model.load_state_dict(read(path))
    return EfficientViTSamPredictor(model.to(pick_device(device)).eval())


def main():
    c = Compressor()
    opts = [(4, "group"), (8, "group")]
    sens = c.sensitivity(opts)
    report = {}
    for tag, budget, huff in (("fp32", None, False), ("mixed35", 35, False), ("mixed35_huffman", 35, True),
                              ("mixed25", 25, False)):
        plan = c.search(sens, opts, budget) if budget else {}
        path = MODELS / f"{tag}.pedge"
        save(path, c.orig, plan, huff)
        start = time.time()
        got = read(path)
        sec = time.time() - start
        estimate = c.apply(plan)  # the simulated model
        sim = {k: v.cpu() for k, v in c.m.state_dict().items()}
        assert list(got) == list(sim)
        worst = max(float((got[k].float() - sim[k].float()).abs().max()) for k in sim if sim[k].numel())
        assert worst <= 1e-6, (tag, worst)
        report[tag] = dict(bytes=path.stat().st_size, mb=round(path.stat().st_size / 1e6, 2),
                           simulated_mb=round(estimate, 2), load_s=round(sec, 2), max_weight_diff=worst)
        print(tag, report[tag], flush=True)
    if "--score" in sys.argv:  # the files themselves, on the 50 sample images
        from evaluate import score
        for tag in report:
            s = score(load_packed(MODELS / f"{tag}.pedge"), c.names)
            for k in ("box", "point"):
                report[tag][f"{k}_dice_50"] = round(float(np.mean([x["dice"] for x in s if x["prompt"] == k])), 3)
            print(tag, report[tag], flush=True)
        # only a scored run updates the tracked report
        (ROOT / "results" / "export.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
