"""Local web demo: the full-size and compressed models side by side. Open http://localhost:8000
Listens on 127.0.0.1 only. Uploads are decoded in memory and never saved."""
import argparse
import base64
import csv
import io
import json
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import torch
from PIL import Image

from evaluate import dice_iou, load, prompts_from_mask
from export import MODELS, load_packed
from model import ROOT, predict, timed

FILES = OrderedDict(before="fp32", after="mixed35_huffman", far="mixed25")
MAX_UPLOAD, MAX_SIDE, KEEP = 10 * 1024 * 1024, 4096, 6


class BadRequest(Exception):
    pass


def gallery():
    """Fixed rule, not hand-picked: FP32 box Dice on the 934 new images (2 best, 3 nearest the median, 2 worst),
    plus the largest FP32 to 35 MB change."""
    with open(ROOT / "results" / "metrics.csv") as f:
        old = {r["name"] for r in csv.DictReader(f)}
    d = {}
    with open(ROOT / "results" / "full_eval_per_image.csv") as f:
        for r in csv.DictReader(f):
            if r["prompt"] == "box" and r["name"] not in old and r["config"] in ("FP32", "Mixed 35MB group"):
                d.setdefault(r["name"], {})[r["config"]] = float(r["dice"])
    fp = {n: v["FP32"] for n, v in d.items()}
    order = sorted(fp, key=lambda n: (fp[n], n))
    med = float(np.median(list(fp.values())))
    mid = sorted(order, key=lambda n: (abs(fp[n] - med), n))[:3]
    change = max(order, key=lambda n: (abs(fp[n] - d[n]["Mixed 35MB group"]), n))
    out = [(n, "Typical") for n in mid] + [(n, "Best") for n in order[:-3:-1]] + [(n, "Worst") for n in order[:2]]
    if change not in {n for n, _ in out}:
        out.append((change, "Biggest change"))
    return [dict(name=n, label=k, before=round(fp[n], 3), after=round(d[n]["Mixed 35MB group"], 3)) for n, k in out]


def averages():
    with open(ROOT / "results" / "full_eval.csv") as f:
        r = {x["config"]: x for x in csv.DictReader(f) if x["subset"] == "new"}
    return dict(n=int(r["FP32"]["n"]), rows=[
        dict(name=label, **{k: r[c][f"{k}_dice"] and f"{float(r[c][k + '_dice']):.3f}" for k in ("box", "point")}) for label, c in (
            ("Before (full size)", "FP32"), ("After (35 MB)", "Mixed 35MB group"), ("Too far (25 MB)", "Mixed 25MB group"),
            ("Box fill, no AI", "box fill"), ("Oval in box, no AI", "ellipse fill"),
            ("Circle at click, no AI", "disc at click"))])


def png(mask):
    return base64.b64encode(cv2.imencode(".png", mask.astype(np.uint8) * 255)[1].tobytes()).decode()


def jpeg(image):
    return base64.b64encode(cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                         [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()


def decode_upload(body):
    try:
        im = Image.open(io.BytesIO(body), formats=("JPEG", "PNG"))
        if max(im.size) > MAX_SIDE or min(im.size) < 32:
            raise BadRequest(f"Image sides must be 32 to {MAX_SIDE} pixels")
        return np.array(im.convert("RGB"))
    except BadRequest:
        raise
    except Exception:
        raise BadRequest("Not a readable JPEG or PNG image")


class App:
    def __init__(self, device):
        missing = [f for f in FILES.values() if not (MODELS / f"{f}.pedge").exists()]
        if missing:
            raise SystemExit(f"Missing model files {missing}: run src/export.py first")
        self.models = {k: load_packed(MODELS / f"{f}.pedge", device) for k, f in FILES.items()}
        self.repeats = 3
        self.lock, self.images = threading.Lock(), OrderedDict()
        self.gallery = gallery()
        self.allowed = {g["name"] for g in self.gallery}
        self.radius = json.loads((ROOT / "results" / "click_baseline.json").read_text())["radius_frac_of_short_side"]
        size = {f: (MODELS / f"{f}.pedge").stat().st_size for f in ("fp32", "mixed35", "mixed35_huffman", "mixed25")}
        self.info = dict(gallery=self.gallery, averages=averages(), bytes=size, device=device)
        for p in self.models.values():  # warm-up, not timed
            for _ in range(3):
                p.set_image(np.zeros((512, 512, 3), np.uint8))
                predict(p, point=[256, 256])

    @torch.inference_mode()  # grad mode is per thread, and each request has its own
    def open(self, image, gt=None, name=None):
        with self.lock:
            # Fair timing: an untimed warm-up, then rotated order and the median. Whichever model runs first in a
            # new thread pays the start-up cost, which would look like a speed difference that is not real.
            keys, ms, feats = list(self.models), {k: [] for k in self.models}, {}
            self.models[keys[0]].set_image(image)
            for i in range(self.repeats):
                for k in keys[i % len(keys):] + keys[:i % len(keys)]:
                    p = self.models[k]
                    ms[k].append(timed(p, p.set_image, image)[1])
                    feats[k] = (p.features, p.original_size, p.input_size)
            enc = {k: round(float(np.median(v)), 1) for k, v in ms.items()}
            key = uuid.uuid4().hex
            self.images[key] = dict(image=image, gt=gt, feats=feats)
            while len(self.images) > KEEP:
                self.images.popitem(last=False)
        tested = None
        if gt is not None:
            point, box = prompts_from_mask(gt)
            tested = dict(point=point, box=box)
        return dict(id=key, name=name, width=image.shape[1], height=image.shape[0], jpeg=jpeg(image),
                    encoder_ms=enc, truth=png(gt) if gt is not None else None, tested=tested)

    @torch.inference_mode()
    def run(self, q):
        with self.lock:
            it = self.images.get(str(q.get("id")))
            if it is None:
                raise BadRequest("Image expired: choose it again")
            h, w = it["image"].shape[:2]
            kind = "box" if "box" in q else "point"
            xy, need = q.get(kind), 4 if kind == "box" else 2
            if not (isinstance(xy, list) and len(xy) == need
                    and all(type(v) in (int, float) and np.isfinite(v) for v in xy)):
                raise BadRequest(f"{kind} needs {need} numbers")
            if any(not 0 <= v <= (w, h)[i % 2] for i, v in enumerate(xy)):
                raise BadRequest(f"{kind} is outside the image ({w}x{h})")
            if kind == "box" and (xy[2] - xy[0] < 3 or xy[3] - xy[1] < 3):
                raise BadRequest("Box is too small")
            masks, out = {}, {}
            for k, p in self.models.items():
                p.features, p.original_size, p.input_size = it["feats"][k]
                p.is_image_set = True
                predict(p, **{kind: xy})  # warm-up, not timed
                (m, _), ms = timed(p, predict, p, **{kind: xy})
                masks[k] = m
                out[k] = dict(mask=png(m), decoder_ms=round(ms, 1), area=round(100 * float(m.mean()), 1))
        yy, xx = np.mgrid[:h, :w]
        if kind == "box":
            x0, y0, x1, y1 = xy
            base = dict(fill=(xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1),
                        ellipse=((xx - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2
                        + ((yy - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2 <= 1)
        else:
            base = dict(circle=(xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= (self.radius * min(h, w)) ** 2)
        for k, m in base.items():
            out[k] = dict(mask=png(m))
            masks[k] = m
        if it["gt"] is not None:
            for k, m in masks.items():
                out[k]["dice"] = round(float(dice_iou(m, it["gt"])[0]), 3)
        return dict(kind=kind, results=out, overlap=round(float(dice_iou(masks["before"], masks["after"])[0]), 3),
                    differ=png(masks["before"] ^ masks["after"]),
                    differ_pct=round(100 * float((masks["before"] ^ masks["after"]).mean()), 2))

    def open_gallery(self, name):
        if not isinstance(name, str) or name not in self.allowed:
            raise BadRequest("Unknown gallery image")
        return self.open(*load(name), name=name)


def handler(app):
    class H(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self):  # refuse other sites' pages talking to this server
            # VS Code may forward to another local port, so any localhost port is accepted
            name = self.headers.get("Host", "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            ok = name in ("localhost", "127.0.0.1")
            return ok and (origin is None or origin.split("//")[-1].rsplit(":", 1)[0] in ("localhost", "127.0.0.1"))

        def do_GET(self):
            if not self.local():
                return self.reply(403, dict(error="Local use only"))
            if self.path == "/":
                return self.reply(200, (ROOT / "web" / "index.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/info":
                return self.reply(200, app.info)
            if self.path.startswith("/thumb/") and self.path[7:] in app.allowed:
                im = load(self.path[7:])[0]
                s = 160 / max(im.shape[:2])
                im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                return self.reply(200, base64.b64decode(jpeg(im)), "image/jpeg")
            self.reply(404, dict(error="Not found"))

        def do_POST(self):
            if not self.local():
                return self.reply(403, dict(error="Local use only"))
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_UPLOAD:
                self.close_connection = True
                return self.reply(413, dict(error="File is too large (10 MB limit)"))
            body = self.rfile.read(n)
            try:
                if self.path == "/api/upload":
                    return self.reply(200, app.open(decode_upload(body)))
                try:
                    q = json.loads(body)
                    assert isinstance(q, dict)
                except Exception:
                    raise BadRequest("Expected a JSON object")
                if self.path == "/api/image":
                    return self.reply(200, app.open_gallery(q.get("name")))
                if self.path == "/api/predict":
                    return self.reply(200, app.run(q))
                self.reply(404, dict(error="Not found"))
            except BadRequest as e:
                self.reply(400, dict(error=str(e)))

        def log_message(self, *a):
            pass
    return H


def snapshot(app):
    """Static backup for the talk: image with truth, before, after, too far, for every gallery image."""
    out = ROOT / "results" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    for i, g in enumerate(app.gallery):
        image, gt = load(g["name"])
        meta = app.open_gallery(g["name"])
        r = app.run(dict(id=meta["id"], box=meta["tested"]["box"]))["results"]
        tiles = []
        for title, m in (("Correct outline", gt), *((t, cv2.imdecode(np.frombuffer(base64.b64decode(
                r[k]["mask"]), np.uint8), 0) > 127) for t, k in (("Before 139 MB", "before"), ("After 33 MB", "after"),
                                                                  ("Too far 25 MB", "far")))):
            t = image.copy()
            edges = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            cv2.drawContours(t, edges, -1, (255, 120, 60), max(2, t.shape[0] // 150))
            t = cv2.resize(t, (400, 400 * t.shape[0] // t.shape[1]))
            k = dict(Before="before", After="after", Too="far").get(title.split()[0])
            text = title + (f"  Dice {r[k]['dice']:.3f}" if k else "")
            bar = np.full((36, 400, 3), (11, 60, 73), np.uint8)
            cv2.putText(bar, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(np.vstack([bar, t]))
        path = out / f"{i + 1}_{g['label'].lower().replace(' ', '_')}.png"
        cv2.imwrite(str(path), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
        print(path.relative_to(ROOT), {k: r[k]["dice"] for k in FILES}, "tested:", g["before"], g["after"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threads", type=int, help="CPU threads")
    ap.add_argument("--snapshot", action="store_true", help="write static images to results/demo and exit")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.set_grad_enabled(False)
    start = time.time()
    app = App(device)
    if a.snapshot:
        return snapshot(app)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(app))
    print(f"Ready in {time.time() - start:.0f}s on {device}. Open http://localhost:{a.port}  (Ctrl+C stops)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
