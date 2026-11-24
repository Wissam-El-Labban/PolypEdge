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
Huffman coding. The gain is file size only: weights are unpacked to FP32 to run, so speed and memory are about the same.
Gallery images follow a fixed rule (3 typical, 2 best, 2 worst, biggest change), by FP32 box Dice on the 934 new images.

Two-minute talk: (1) open the first Typical image and press "Use tested box", compare Before and After; (2) show the size
bars; (3) tick "Show 25 MB"; (4) open "Biggest change" to show where compression fails; (5) press "Use tested click" and
point at the table: on average a plain circle (0.633) beats the full-size model (0.592) on clicks.

## Slides
    cd slides && pdflatex prototype.tex

Dataset: Kvasir-SEG, research/educational use only. Jha et al., MMM 2020, https://doi.org/10.1007/978-3-030-37734-2_37
