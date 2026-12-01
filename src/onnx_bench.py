"""Real CPU speed: EfficientViT-SAM-L0 in PyTorch vs ONNX Runtime FP32 and INT8 (dynamic, static QDQ per-channel).
Measures file size, encoder/decoder latency (4 threads), peak memory and Dice on the 50 sample images.
Every variant is timed in its own subprocess, one after another, so the peak RSS belongs to that variant only.
INT8 here means 8-bit weights and activations run as integer kernels; it is not the 4/8-bit .pedge storage format.
    python onnx_bench.py            # export, quantize, score; writes results/onnx_cpu.json
    python onnx_bench.py --latency  # then, with nothing else running: latency and peak memory into the same file
    python onnx_bench.py --build    # only write models/onnx/*.onnx (the web demo needs them)"""
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

THREADS = 4
WARMUP, RUNS = 10, 50
VARIANTS = ("pytorch_fp32", "fp32", "int8_dynamic", "int8_static", "int8_static_conv")
DECODER = {"int8_static_conv": "fp32"}  # variants that reuse another variant's decoder file


def peak_mb():
    """VmHWM: peak resident memory of this process. Unlike ru_maxrss, it is not carried over from the parent by exec."""
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024


def child(variant, onnx_dir, inputs):
    """Time encoder and decoder; print JSON. Imports only what the variant needs, so peak RSS is that variant's."""
    base_rss = peak_mb()
    d = np.load(inputs)
    images, coords, labels = d["images"], d["coords"], d["labels"]
    if variant == "pytorch_fp32":
        import torch
        torch.set_num_threads(THREADS)
        from model import load_predictor
        base_rss = peak_mb()
        p = load_predictor("cpu")
        dec = decoder_module(p.model)

        def enc(x):
            with torch.inference_mode():
                return p.model.image_encoder(torch.from_numpy(x)).numpy()

        def run_dec(e, c, lab):
            with torch.inference_mode():
                return dec(torch.from_numpy(e), torch.from_numpy(c), torch.from_numpy(lab))
    else:
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = THREADS, 1
        se = ort.InferenceSession(os.path.join(onnx_dir, f"encoder_{variant}.onnx"), o, providers=["CPUExecutionProvider"])
        sd = ort.InferenceSession(os.path.join(onnx_dir, f"decoder_{DECODER.get(variant, variant)}.onnx"), o, providers=["CPUExecutionProvider"])

        def enc(x):
            return se.run(None, {"input_image": x})[0]

        def run_dec(e, c, lab):
            return sd.run(None, {"image_embeddings": e, "point_coords": c, "point_labels": lab})
    te, td = [], []
    for i in range(WARMUP + RUNS):
        k = i % len(images)
        t = time.perf_counter()
        e = enc(images[k:k + 1])
        t1 = time.perf_counter()
        run_dec(e, coords[k:k + 1], labels[k:k + 1])
        t2 = time.perf_counter()
        if i >= WARMUP:
            te.append((t1 - t) * 1000)
            td.append((t2 - t1) * 1000)
    stats = {f"{n}_{s}_ms": round(float(f(v)), 1) for n, v in (("encoder", te), ("decoder", td))
             for s, f in (("median", np.median), ("p95", lambda x: np.percentile(x, 95)))}
    stats.update(peak_rss_mb=round(peak_mb(), 1), rss_before_model_mb=round(base_rss, 1))
    print(json.dumps(stats))


class OrtPredictor:
    """Drop-in for EfficientViTSamPredictor (the parts model.predict, model.timed and webdemo.py use) that runs an
    8-bit encoder and decoder with ONNX Runtime on the CPU. A CPU FP32 model supplies only the preprocessing,
    coordinate mapping and mask upscaling, so masks match the all-ONNX pipeline scored in results/onnx_cpu.json."""

    def __init__(self, onnx_dir, variant="int8_static", threads=THREADS):
        import onnxruntime as ort
        import torch

        from model import load_predictor
        self.ref = load_predictor("cpu")
        self.model, self.device = self.ref.model, torch.device("cpu")
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        self.enc, self.dec = (ort.InferenceSession(str(onnx_dir / f"{part}_{v}.onnx"), o,
                                                   providers=["CPUExecutionProvider"])
                              for part, v in (("encoder", variant), ("decoder", DECODER.get(variant, variant))))
        self.features, self.is_image_set = None, False

    def set_image(self, image):
        import torch
        from segment_anything.utils.transforms import ResizeLongestSide
        self.original_size = image.shape[:2]
        self.input_size = ResizeLongestSide.get_preprocess_shape(*self.original_size, self.model.image_size[0])
        x = self.model.transform(image).unsqueeze(0).numpy().astype(np.float32)
        self.features = torch.from_numpy(self.enc.run(None, {"input_image": x})[0])
        self.is_image_set = True

    def predict(self, point_coords=None, point_labels=None, box=None, multimask_output=False):
        import torch
        if box is not None:
            c, lab = np.asarray(box, float).reshape(1, 2, 2), np.array([[2, 3]], np.float32)
        else:
            c, lab = np.asarray(point_coords, float)[None], np.asarray(point_labels, np.float32)[None]
        self.ref.original_size, self.ref.input_size = self.original_size, self.input_size
        c = self.ref.apply_coords(c).astype(np.float32)
        low, iou = self.dec.run(None, {"image_embeddings": self.features.numpy(), "point_coords": c,
                                       "point_labels": lab})
        up = self.model.postprocess_masks(torch.from_numpy(low), self.input_size, self.original_size)
        return (up > 0)[0].numpy(), iou.reshape(-1), low[0]


def decoder_module(model):
    """Upstream ONNX decoder wrapper, but keeping mask 0 like predict(multimask_output=False)."""
    from model import ROOT
    path = ROOT / "third_party/efficientvit/applications/efficientvit_sam/deployment/onnx/export_decoder.py"
    spec = importlib.util.spec_from_file_location("export_decoder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class Dec(mod.DecoderOnnxModel):
        def forward(self, image_embeddings, point_coords, point_labels):
            masks, scores = super().forward(image_embeddings, point_coords, point_labels)
            return masks[:, :1], scores[:, :1]
    return Dec(model, return_single_mask=False).eval()


def main():
    import cv2
    import onnx
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from onnxsim import simplify

    from evaluate import dice_iou, load, prompts_from_mask
    from model import ROOT, load_predictor

    torch.set_num_threads(THREADS)
    out_dir = ROOT / "models" / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = load_predictor("cpu")
    m = p.model
    names = json.loads((ROOT / "data" / "sample.json").read_text())["names"]
    calib = json.loads((ROOT / "data" / "calib.json").read_text())["names"]
    assert not set(names) & set(calib)

    def prep(image):
        p.set_image(image)  # sets original/input size; features unused below
        return m.transform(image).unsqueeze(0).numpy().astype(np.float32)

    def prompt(kind, point, box):
        """Decoder inputs in the 1024 frame: one point (label 1), or a box as corners (labels 2, 3)."""
        if kind == "point":
            c, lab = np.array([[point]], float), np.array([[1]], np.float32)
        else:
            c, lab = np.array([box], float).reshape(1, 2, 2), np.array([[2, 3]], np.float32)
        return p.apply_coords(c).astype(np.float32), lab

    out_json = ROOT / "results" / "onnx_cpu.json"
    if "--latency" in sys.argv:
        return latency_step(json.loads(out_json.read_text()), out_dir, names, prep, prompt, out_json)

    # 1. Export FP32 encoder and decoder.
    dec = decoder_module(m)
    x = torch.randn(1, 3, 512, 512)
    emb = m.image_encoder(x)
    paths = {}
    for part, module, args, inames, onames, axes in (
            ("encoder", m.image_encoder, (x,), ["input_image"], ["image_embeddings"], None),
            ("decoder", dec, (emb, torch.rand(1, 2, 2) * 1024, torch.tensor([[2., 3.]])),
             ["image_embeddings", "point_coords", "point_labels"], ["masks", "iou_predictions"],
             {"point_coords": {1: "num_points"}, "point_labels": {1: "num_points"}})):
        path = out_dir / f"{part}_fp32.onnx"
        with torch.no_grad():
            torch.onnx.export(module, args, str(path), opset_version=17, input_names=inames, output_names=onames,
                              dynamic_axes=axes, do_constant_folding=True, dynamo=False)
        sm, ok = simplify(onnx.load(str(path)))
        assert ok, part
        onnx.save(sm, str(path))
        paths[part, "fp32"] = path
    print("exported", flush=True)

    # 2. INT8: dynamic (weights int8, activations quantized on the fly) and static QDQ calibrated on calib images.
    calib_inputs = [prep(load(n)[0]) for n in calib]
    calib_dec = []
    se = ort.InferenceSession(str(paths["encoder", "fp32"]), providers=["CPUExecutionProvider"])
    for n in calib:
        image, gt = load(n)
        xin = prep(image)
        e = se.run(None, {"input_image": xin})[0]
        pt, box = prompts_from_mask(gt)
        for kind in ("point", "box"):
            c, lab = prompt(kind, pt, box)
            calib_dec.append({"image_embeddings": e, "point_coords": c, "point_labels": lab})

    class Reader(CalibrationDataReader):
        def __init__(self, feeds):
            self.it = iter(feeds)

        def get_next(self):
            return next(self.it, None)

    for part, feeds in (("encoder", [{"input_image": v} for v in calib_inputs]), ("decoder", calib_dec)):
        src = paths[part, "fp32"]
        pre = out_dir / f"{part}_pre.onnx"
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        paths[part, "int8_dynamic"] = out_dir / f"{part}_int8_dynamic.onnx"
        # uint8 weights: ORT's CPU ConvInteger kernel has no int8-weight version
        quantize_dynamic(str(pre), str(paths[part, "int8_dynamic"]), weight_type=QuantType.QUInt8, per_channel=True)
        paths[part, "int8_static"] = out_dir / f"{part}_int8_static.onnx"
        # decoder: one prompt shape per reader pass; ORT needs a fixed set of tensors per calibration batch
        quantize_static(str(pre), str(paths[part, "int8_static"]), Reader(feeds), quant_format=QuantFormat.QDQ,
                        per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
        if part == "encoder":  # Conv only: attention MatMul/Div stay FP32; the decoder stays FP32
            paths[part, "int8_static_conv"] = out_dir / f"{part}_int8_static_conv.onnx"
            quantize_static(str(pre), str(paths[part, "int8_static_conv"]), Reader(feeds),
                            quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                            activation_type=QuantType.QUInt8, op_types_to_quantize=["Conv"])
        else:
            paths[part, "int8_static_conv"] = paths[part, "fp32"]
        pre.unlink()
    print("quantized", flush=True)
    if "--build" in sys.argv:  # model files only (used by run_demo.sh); no scoring, no timing
        return

    # 3. Accuracy on the 50 sample images, all-ONNX pipeline (PyTorch for the reference row).
    report = {}
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    sess = {k: ort.InferenceSession(str(v), o, providers=["CPUExecutionProvider"]) for k, v in paths.items()}
    feat_diff = []
    for variant in VARIANTS:
        d = {"point": [], "box": []}
        for n in names:
            image, gt = load(n)
            xin = prep(image)
            pt, box = prompts_from_mask(gt)
            with torch.inference_mode():
                ref = m.image_encoder(torch.from_numpy(xin)).numpy()
            e = ref if variant == "pytorch_fp32" else sess["encoder", variant].run(None, {"input_image": xin})[0]
            if variant == "fp32":
                feat_diff.append(float(np.abs(e - ref).max()))
            for kind in ("point", "box"):
                c, lab = prompt(kind, pt, box)
                if variant == "pytorch_fp32":
                    with torch.inference_mode():
                        low = dec(torch.from_numpy(e), torch.from_numpy(c), torch.from_numpy(lab))[0]
                else:
                    low = torch.from_numpy(sess["decoder", variant].run(
                        None, {"image_embeddings": e, "point_coords": c, "point_labels": lab})[0])
                mask = (m.postprocess_masks(low, p.input_size, p.original_size) > 0)[0, 0].numpy()
                d[kind].append(dice_iou(mask, gt)[0])
        report[variant] = {f"{k}_dice_50": round(float(np.mean(v)), 3) for k, v in d.items()}
        if variant != "pytorch_fp32":
            report[variant]["file_mb"] = round(sum(paths[pt_, variant].stat().st_size
                                                   for pt_ in ("encoder", "decoder")) / 1e6, 1)
            report[variant]["encoder_mb"] = round(paths["encoder", variant].stat().st_size / 1e6, 1)
        print(variant, report[variant], flush=True)
    report["pytorch_fp32"]["file_mb"] = round((ROOT / "checkpoints" / "efficientvit_sam_l0.pt").stat().st_size / 1e6, 1)
    report["fp32"]["max_feature_diff_vs_pytorch"] = round(max(feat_diff), 6)
    assert max(feat_diff) < 1e-3, max(feat_diff)
    for k in ("point", "box"):
        assert abs(report["fp32"][f"{k}_dice_50"] - report["pytorch_fp32"][f"{k}_dice_50"]) <= 0.005
    out_json.write_text(json.dumps(report, indent=1))
    print("accuracy written; now run with --latency on an idle machine", flush=True)


def latency_step(report, out_dir, names, prep, prompt, out_json):
    """4. Latency and peak memory, one fresh process per variant, nothing else running."""
    import onnxruntime as ort
    import torch

    from evaluate import load, prompts_from_mask
    inputs = out_dir / "bench_inputs.npz"
    imgs, cs, ls = [], [], []
    for n in names[:20]:
        image, gt = load(n)
        imgs.append(prep(image)[0])
        c, lab = prompt("box", *prompts_from_mask(gt))
        cs.append(c[0])
        ls.append(lab[0])
    np.savez(inputs, images=np.stack(imgs), coords=np.stack(cs), labels=np.stack(ls))
    for variant in VARIANTS:
        r = subprocess.run([sys.executable, __file__, "--child", variant, str(out_dir), str(inputs)],
                           capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        assert r.returncode == 0, r.stderr[-2000:]
        report[variant].update(json.loads(r.stdout.strip().splitlines()[-1]))
        print(variant, report[variant], flush=True)
    inputs.unlink()
    report["setup"] = dict(threads=THREADS, warmup=WARMUP, runs=RUNS, cpu=cpu_name(), ort=ort.__version__,
                           torch=torch.__version__, images="first 20 of sample.json, preprocessed; box prompts",
                           dice="50 sample images, all-ONNX pipeline (encoder + decoder)")
    out_json.write_text(json.dumps(report, indent=1))


def cpu_name():
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(*sys.argv[2:5])
    else:
        main()
