"""Download a fixed random sample of Kvasir-SEG (research/educational use; cite Jha et al. 2020)."""
import json
import random
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "berkaytrhn/kvasir-seg"  # file mirror; the official site's TLS certificate failed verification
ROOT = Path(__file__).resolve().parents[1]


def list_names(rev):
    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=rev)
    return sorted(Path(f).name for f in files if f.startswith("Kvasir-SEG/images/") and f.endswith(".jpg"))


def download(sample, rev, out):
    for name in sample:
        for kind in ("images", "masks"):
            hf_hub_download(REPO, f"Kvasir-SEG/{kind}/{name}", repo_type="dataset", revision=rev,
                            local_dir=ROOT / "data" / "kvasir-seg")
    (ROOT / "data" / out).write_text(json.dumps({"repo": REPO, "revision": rev, "names": sample}, indent=1))
    print(f"{len(sample)} images, revision {rev}, {out}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["calib"]:  # calibration images: never overlap the evaluation sample
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
        base = json.loads((ROOT / "data" / "sample.json").read_text())
        pool = [x for x in list_names(base["revision"]) if x not in set(base["names"])]
        download(sorted(random.Random(1).sample(pool, n)), base["revision"], "calib.json")
    else:
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
        rev = HfApi().dataset_info(REPO).sha
        download(sorted(random.Random(0).sample(list_names(rev), n)), rev, "sample.json")
