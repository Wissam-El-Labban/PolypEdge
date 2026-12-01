# EfficientViT-SAM polyp segmentation prototype

Promptable segmentation with pretrained EfficientViT-SAM-L0 (no training).

## Setup (Python 3.10)
    python -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -r requirements.txt
    git clone https://github.com/mit-han-lab/efficientvit third_party/efficientvit
    git -C third_party/efficientvit checkout de7d7733cc0329f391b33f1f459271562ec27bd5
    mkdir -p checkpoints && curl -fL -o checkpoints/efficientvit_sam_l0.pt https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt

## Minimal working version
    .venv/bin/python src/segment.py --image third_party/efficientvit/assets/fig/cat.jpg --point 280 190 --out results/point.png
    .venv/bin/python src/segment.py --image third_party/efficientvit/assets/fig/cat.jpg --box 180 60 640 400 --out results/box.png
Add `--device cpu` for CPU.

## Evaluation and demo
    .venv/bin/python src/get_data.py 50
    .venv/bin/python src/evaluate.py
    .venv/bin/python src/demo.py IMAGE

Prompts are derived from ground-truth masks to simulate a user (interior point; tight box). Components under
20 px are ignored when building prompts because some masks contain stray pixels. Scoring uses the full mask.

## Compression experiments (simulated weight quantization)
    .venv/bin/python src/get_data.py calib 16      # 16 calibration images, disjoint from the 50 evaluation images
    .venv/bin/python src/compress.py

`compress.py` quantizes the encoder weights in memory and scores each configuration with the same point and box prompts:
FP32, W8 and W4 (per-channel, per-group of 64, and group + AWQ-style activation-aware scaling), then a greedy
mixed-precision search (4/8/32 bits per layer) under 25, 35, 45 and 60 MB budgets, plus a no-AWQ ablation.
Layer sensitivity and AWQ scales are fit on the calibration images only (asserted disjoint from the evaluation set).
It re-runs FP32 at the end and asserts it reproduces the first result.

Outputs: `results/compression.csv` (Dice and size per config, with paired-bootstrap 95% CIs of the change from FP32),
`results/sensitivity.csv` (per-layer error at 4 and 8 bits), `results/baselines.json` (no-model box and ellipse fill),
`results/compression.png` / `.pdf` (size vs. Dice).

Notes: this simulates quantization, so it shows accuracy and size, not speed. Always read box Dice next to the
no-model baselines and point Dice. With n=50, differences of a few hundredths are noise.

## Web demo: before and after compression
On Linux, one command. It installs and downloads anything missing (first time: several GB), then starts:

    ./run_demo.sh
Open http://localhost:8000 when it prints `Ready`. Ctrl+C stops it. Options: `--device cpu` (no GPU), `--port N`,
`--threads N`, `--snapshot` (no browser: prints scores and writes pictures to `results/demo/`).
The server listens on its own machine only. If git, curl or OpenCV's system libraries are missing, it asks for sudo.

By hand, after Setup above:

    .venv/bin/python src/get_data.py 50 && .venv/bin/python src/get_data.py calib 16
    (cd src && ../.venv/bin/python -c 'import json; from full_eval import fetch, ROOT; s = json.loads((ROOT / "data/sample.json").read_text()); fetch(s["revision"], s["repo"])')
    .venv/bin/python src/export.py                 # writes and checks models/*.pedge
    .venv/bin/python src/webdemo.py
To repeat the 984-image evaluation itself: `.venv/bin/python src/full_eval.py` (about 8 min on an A10G).
To stop a demo that is still running: `pkill -f '[w]ebdemo.py'`

Every model gets the same image and the same prompt. Files on disk: 139.3 MB full size, 35.1 MB packed, 33.0 MB with
Huffman coding, 25.1 MB for the 25 MB models. For these `.pedge` files the gain is file size only: weights are unpacked
to FP32 to run, so speed and memory are about the same.

Panels beyond Before and After:
- **Too far: 25 MB** and **25 MB, retrained**: tick "Show 25 MB". The retrained model is `models/qat25.pedge`, the exact
  file behind `results/qat.json`. It is the one model file kept in git (SHA-256 `bf17fdb8…52358f2`), and the demo never
  retrains it.
- **8-bit on CPU**: tick "Show 8-bit on CPU". The static INT8 ONNX model really runs on the CPU (4 threads). Its
  subtitle shows its live encoder time next to the full-size model timed on the same CPU. `run_demo.sh` builds its
  files once with `src/onnx_bench.py --build` (about 2 minutes).
- **Shift box 20% / Loosen box 25%**: rerun every model on a sloppier version of the last box. The dashed white box is
  the original. The message line gives each model's Dice change.
- **Final experiments**: tables from the committed results (real CPU speed, sloppy boxes, bigger models, retraining).

Gallery images follow a fixed rule (3 typical, 2 best, 2 worst, biggest change) by FP32 box Dice. Candidates are only
the 467 test images of the retraining split, so the retrained model's scores are fair. The biggest-change image is
also the first Worst image, so the gallery shows 7. `--snapshot` checks that the retrained model reproduces its
reported Dice on every gallery image.

Talk (about 3 minutes):
1. Open the first Typical image and press "Use tested box". Compare Before and After.
2. Show the size bars.
3. Tick "Show 25 MB": the old 25 MB model just draws the box, and the retrained one follows the polyp again.
4. Tick "Show 8-bit on CPU": it is about 2.5 times faster than the full-size model on the same CPU, but the mask is
   blotchy.
5. Press "Shift box 20%" a few times: every model drops, often more than from compression.
6. Open the first Worst image to show where the models fail.
7. Press "Use tested click" and point at the table: on average a plain circle (0.633) beats the full-size model (0.592)
   on clicks.
8. Scroll to "Final experiments" for the averages behind each step.

## Final experiments
All on the 984 images outside the calibration set, unless noted. Setup above, plus `checkpoints/` holding
`efficientvit_sam_l1.pt` and `efficientvit_sam_l2.pt` (same Hugging Face repo as L0), and `sam_vit_b_01ec64.pth`
(https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth).

**Sloppy prompts**: `.venv/bin/python src/sloppy.py` (~7 min on a T4). The tight box is shifted by 10% or 20% of its size
(seeded random direction), or grown by 10% or 25% on each side, using the same boxes for every model and for the
box/ellipse fills. Output: `results/sloppy_prompts.csv`, with 95% CIs against the tight box and against FP32.

| Box Dice | tight | shift 10% | shift 20% | loose 10% | loose 25% |
|---|---|---|---|---|---|
| FP32 | 0.942 | 0.844 | 0.671 | 0.865 | 0.695 |
| Mixed 35 MB | 0.936 | 0.833 | 0.628 | 0.839 | 0.671 |
| Mixed 25 MB | 0.793 | 0.764 | 0.695 | 0.643 | 0.492 |
| ellipse fill | 0.870 | 0.809 | 0.712 | 0.757 | 0.598 |
| box fill | 0.805 | 0.767 | 0.696 | 0.655 | 0.507 |

The models lose much more to a sloppy box than to compression. At a 20% shift, a plain ellipse beats FP32. The 25 MB
model tracks box fill at every perturbation, so it mostly returns the box.

**More baselines**: `.venv/bin/python src/more_baselines.py`, then `--latency` with nothing else running.
Output: `results/more_baselines.json`.

| Model | FP32 MB | box Dice | point Dice | encoder ms, T4 | encoder ms, CPU 4 threads |
|---|---|---|---|---|---|
| EfficientViT-SAM L0 (ours) | 139 | 0.942 | 0.592 | 24 | 533 |
| L0 Mixed 35 MB | 35 | 0.935 | 0.588 | same | same |
| EfficientViT-SAM L1 | 191 | 0.942 | 0.587 | 31 | 655 |
| EfficientViT-SAM L2 | 245 | 0.941 | 0.647 | 39 | 894 |
| SAM ViT-B | 375 | 0.898 | 0.660 | 359 | 10002 |

L0 accuracy rows are from `results/full_eval.csv`. Latency includes preprocessing, and the decoder adds about 5 ms
(T4) or 60 ms (CPU). On boxes, L0 matches L1/L2 and beats SAM ViT-B, at 15–19× less CPU time than ViT-B. Points are where
the bigger models help.

**Real speed on CPU**: `.venv/bin/python src/onnx_bench.py`, then `--latency` with nothing else running. Exports the
L0 encoder and decoder to ONNX and builds 8-bit models with ONNX Runtime. These are real int8 kernels, not the 4/8-bit
`.pedge` storage. Dice is on the 50 sample images with an all-ONNX pipeline. Each variant is timed in a fresh process
(4 threads, 10 warm-up + 50 runs, box prompt). Peak memory is that process's VmHWM. Output: `results/onnx_cpu.json`.

| L0 on CPU (Xeon 8259CL, 4 threads) | files MB | box Dice | point Dice | encoder ms | decoder ms | peak MB |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 139 | 0.939 | 0.607 | 611 | 58 | 987 |
| ONNX Runtime FP32 | 148 | 0.939 | 0.607 | 956 | 81 | 661 |
| ORT INT8 dynamic | 44 | 0.796 | 0.431 | 990 | 73 | 476 |
| ORT INT8 static (QDQ, per-channel) | 39 | 0.581 | 0.077 | **268** | 81 | 324 |
| ORT INT8 static, Conv only | 57 | 0.747 | 0.057 | 423 | 79 | 683 |

ONNX FP32 matches PyTorch (max feature difference 5.5e-5). Only static INT8 is faster (2.3× PyTorch on the encoder), but
plain 8-bit post-training quantization of weights *and activations* breaks accuracy. Keeping the attention in FP32
(Conv only) recovers part of it. Percentile calibration ran out of memory on this 15 GB machine. A fast and accurate
INT8 model therefore needs activation-aware training (see QAT below), not just conversion. PyTorch's peak includes about
640 MB for importing torch itself.

**Quantization-aware training at 25 MB**: `.venv/bin/python src/qat.py` (~15 min on a T4). Uses the exact Mixed-25MB plan
of `models/mixed25.pedge`, with straight-through fake quantization in the student. The FP32 model is the teacher:
encoder-feature MSE plus mask-logit BCE, and ground truth is used only to place prompts. The 934 images outside
calib/sample are split 467 train (50 of them validation) / 467 test. Writes `models/qat25.pedge` (25.14 MB) and
`results/qat.json`. The test set is half the usual size.

| 467 test images | box Dice | point Dice |
|---|---|---|
| FP32 (139 MB) | 0.942 | 0.604 |
| post-training Mixed 25 MB | 0.796 | 0.381 |
| QAT Mixed 25 MB | 0.856 (+0.056 to +0.064 vs PTQ) | 0.589 (+0.187 to +0.228 vs PTQ) |

Eight epochs (time-boxed), and validation loss was still falling. Training ran in FP32 because fp16 autocast went to NaN.

## Slides
    cd slides && pdflatex prototype.tex

Dataset: Kvasir-SEG, research/educational use only. Jha et al., MMM 2020, https://doi.org/10.1007/978-3-030-37734-2_37
