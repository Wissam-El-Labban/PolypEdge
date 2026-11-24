"""Huffman size of quantized weights (Deep Compression). Lossless: it changes storage, never accuracy."""
import heapq
from itertools import count

from compress import GROUP, clip_quant, kmeans_quant, n_scales


def code_lengths(freq):
    """{symbol: code length in bits}."""
    if len(freq) == 1:
        return {next(iter(freq)): 1}
    tie = count()
    heap = [(f, next(tie), (s,)) for s, f in freq.items()]
    heapq.heapify(heap)
    depth = dict.fromkeys(freq, 0)
    while len(heap) > 1:
        fa, _, a = heapq.heappop(heap)
        fb, _, b = heapq.heappop(heap)
        for s in a + b:
            depth[s] += 1
        heapq.heappush(heap, (fa + fb, next(tie), a + b))
    return depth


def canonical(lengths):
    """{symbol: bit string}, rebuildable from the lengths alone."""
    out, code, prev = {}, 0, 0
    for s, n in sorted(lengths.items(), key=lambda t: (t[1], t[0])):
        code <<= n - prev
        out[s] = format(code, f"0{n}b")
        code, prev = code + 1, n
    return out


def histogram(codes):
    v, c = codes.unique(return_counts=True)
    return dict(zip(v.tolist(), c.tolist()))


def round_trip(codes):
    x = codes.flatten().tolist()
    table = canonical(code_lengths(histogram(codes)))
    inverse, out, cur = {b: s for s, b in table.items()}, [], ""
    for bit in "".join(table[s] for s in x):
        cur += bit
        if cur in inverse:
            out.append(inverse[cur])
            cur = ""
    return out == x


def layer_mb(w, bits, mode):
    """Huffman payload + code-length table (8 bits per symbol) + scales or codebook, in MB."""
    if mode == "kmeans":
        _, codes, stored = kmeans_quant(w, bits)
    else:
        assert mode in ("group", "clip"), mode
        _, codes = clip_quant(w, bits, ratios=(1.0,)) if mode == "group" else clip_quant(w, bits)
        stored = n_scales(w, GROUP)
    h = histogram(codes)
    n = code_lengths(h)
    return (sum(h[s] * n[s] for s in h) + 8 * 2 ** bits + 32 * stored) / 8e6
