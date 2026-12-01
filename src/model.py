"""Load EfficientViT-SAM-L0 and time its encoder and decoder."""
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "efficientvit"))

from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor  # noqa: E402
from efficientvit.sam_model_zoo import create_efficientvit_sam_model  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "efficientvit_sam_l0.pt"


def pick_device(name="auto"):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def load_predictor(device="auto", name="l0"):
    ckpt = CHECKPOINT.with_name(f"efficientvit_sam_{name}.pt")
    if not ckpt.exists():
        raise SystemExit(f"Missing checkpoint: {ckpt} (see README.md)")
    model = create_efficientvit_sam_model(f"efficientvit-sam-{name}", True, str(ckpt))
    return EfficientViTSamPredictor(model.to(pick_device(device)).eval())


def timed(predictor, fn, *args, **kwargs):
    """Run fn and return (result, milliseconds), waiting for pending GPU work."""
    sync = torch.cuda.synchronize if predictor.device.type == "cuda" else (lambda: None)
    sync()
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    sync()
    return result, (time.perf_counter() - start) * 1000


def predict(predictor, point=None, box=None):
    """Return (mask, predicted_iou) for one foreground point or one XYXY box."""
    import numpy as np

    if (point is None) == (box is None):
        raise ValueError("Give exactly one of point or box")
    masks, ious, _ = predictor.predict(
        point_coords=None if point is None else np.array([point]),
        point_labels=None if point is None else np.array([1]),
        box=None if box is None else np.array(box),
        multimask_output=False,
    )
    return masks[0], float(ious[0])
