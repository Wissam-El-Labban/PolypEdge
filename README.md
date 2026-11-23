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

Dataset: Kvasir-SEG, research/educational use only. Jha et al., MMM 2020, https://doi.org/10.1007/978-3-030-37734-2_37
