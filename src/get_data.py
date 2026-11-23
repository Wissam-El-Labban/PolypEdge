"""Download a fixed random sample of Kvasir-SEG (research/educational use; cite Jha et al. 2020)."""
import json
import random
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "berkaytrhn/kvasir-seg"  # file mirror; the official site's TLS certificate failed verification
ROOT = Path(__file__).resolve().parents[1]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 50

api = HfApi()
rev = api.dataset_info(REPO).sha
files = api.list_repo_files(REPO, repo_type="dataset", revision=rev)
names = sorted(Path(f).name for f in files if f.startswith("Kvasir-SEG/images/") and f.endswith(".jpg"))
sample = sorted(random.Random(0).sample(names, n))
for name in sample:
    for kind in ("images", "masks"):
        hf_hub_download(REPO, f"Kvasir-SEG/{kind}/{name}", repo_type="dataset", revision=rev,
                        local_dir=ROOT / "data" / "kvasir-seg")
(ROOT / "data" / "sample.json").write_text(json.dumps({"repo": REPO, "revision": rev, "names": sample}, indent=1))
print(f"{n} of {len(names)} images, revision {rev}")
