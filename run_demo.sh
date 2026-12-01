#!/usr/bin/env bash
# Start the PolypEdge web demo on Linux: ./run_demo.sh
# Anything missing (Python, packages, model, images) is installed or downloaded first; later runs start straight away.
# Options are passed on: --device cpu, --port 8080, --threads 4, --snapshot
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PY=.venv/bin/python
EVIT=third_party/efficientvit
EVIT_COMMIT=de7d7733cc0329f391b33f1f459271562ec27bd5
CKPT=checkpoints/efficientvit_sam_l0.pt
CKPT_URL=https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt
export PATH="$HOME/.local/bin:$PATH"

port=8000 snapshot=0 args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    -h|--help) sed -n '2,4s/^# //p' "$0"; exit 0 ;;
    --port) port=${args[i+1]:-}; [ -n "$port" ] || { echo "--port needs a number" >&2; exit 2; } ;;
    --port=*) port=${args[i]#*=} ;;
    --snapshot) snapshot=1 ;;
  esac
done

if [ "$snapshot" = 0 ] && (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
  echo "Port $port is in use. The demo may already be running: open http://localhost:$port" >&2
  echo "To stop it: pkill -f '[w]ebdemo.py'. Or choose another port: ./run_demo.sh --port 8080" >&2
  exit 1
fi

system_install() {  # Debian/Ubuntu package names, then the Fedora ones
  local sudo=""
  [ "$(id -u)" = 0 ] || sudo=sudo
  echo "== Installing system packages: $1"
  if command -v apt-get >/dev/null; then $sudo apt-get update -qq; $sudo apt-get install -y $1
  elif command -v dnf >/dev/null; then $sudo dnf install -y $2
  else echo "Please install these with your package manager: $1" >&2; exit 1; fi
}

command -v git >/dev/null && command -v curl >/dev/null || system_install "git curl ca-certificates" "git curl ca-certificates"

packages_ready() { [ -x "$PY" ] && "$PY" -c 'from importlib.util import find_spec as f; import sys; sys.exit(any(f(m) is None for m in "torch torchvision numpy cv2 timm einops scipy huggingface_hub tqdm matplotlib omegaconf onnx onnxsim torchprofile triton segment_anything PIL onnxruntime".split()))' 2>/dev/null; }
if ! packages_ready; then
  command -v uv >/dev/null || { echo "== Installing uv (Python installer)"; curl -LsSf https://astral.sh/uv/install.sh | sh; }
  echo "== Installing Python 3.10 and packages into .venv (several GB, first time only)"
  [ -x "$PY" ] || uv venv --clear --python 3.10 .venv
  uv pip install --index-strategy unsafe-best-match -p "$PY" -r requirements.txt
fi
# OpenCV needs a few system libraries that minimal Linux installs lack.
"$PY" -c 'import cv2' 2>/dev/null || system_install "libgl1 libglib2.0-0" "mesa-libGL glib2"
"$PY" -c 'import cv2'

if [ "$(git -C "$EVIT" rev-parse HEAD 2>/dev/null)" != "$EVIT_COMMIT" ]; then
  echo "== Downloading the EfficientViT code"
  [ -e "$EVIT/.git" ] || git clone -q https://github.com/mit-han-lab/efficientvit "$EVIT"
  git -C "$EVIT" checkout -q "$EVIT_COMMIT"
fi
if [ ! -s "$CKPT" ]; then
  echo "== Downloading the model (139 MB)"
  mkdir -p checkpoints
  curl -fL -o "$CKPT.part" "$CKPT_URL"
  mv "$CKPT.part" "$CKPT"
fi
mkdir -p data
[ -s data/sample.json ] || { echo "== Downloading the sample images"; "$PY" src/get_data.py 50; }
[ -s data/calib.json ] || { echo "== Downloading the calibration images"; "$PY" src/get_data.py calib 16; }
if [ "$(find data/kvasir-seg/Kvasir-SEG/images data/kvasir-seg/Kvasir-SEG/masks -name '*.jpg' 2>/dev/null | wc -l)" -lt 2000 ]; then
  echo "== Downloading the dataset images (about 60 MB)"
  (cd src && "../$PY" -c 'import json; from full_eval import fetch, ROOT; s = json.loads((ROOT / "data/sample.json").read_text()); fetch(s["revision"], s["repo"])')
fi
if [ ! -s models/qat25.pedge ]; then  # the retrained 25 MB model is part of the repository; never retrained here
  echo "models/qat25.pedge is missing: restore it with: git checkout -- models/qat25.pedge" >&2
  exit 1
fi
for m in fp32 mixed35 mixed35_huffman mixed25; do
  if [ ! -s "models/$m.pedge" ]; then
    echo "== Building the compressed models (under a minute on a GPU, much longer on a CPU)"
    "$PY" src/export.py
    break
  fi
done

if [ ! -s models/onnx/encoder_int8_static.onnx ] || [ ! -s models/onnx/decoder_int8_static.onnx ]; then
  echo "== Building the 8-bit models for the CPU panel (about 2 minutes, first time only)"
  "$PY" src/onnx_bench.py --build
fi

exec "$PY" -u src/webdemo.py "$@"
