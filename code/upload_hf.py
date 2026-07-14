"""Upload the comparison viz to a private HF dataset repo. Run from the LOGIN node (needs internet).
Token via env HF_TOKEN (never written to disk)."""
import os, sys
from huggingface_hub import HfApi

OUT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/project/prj-02-phai-lab/lulin/evs/runs/infer_viz"
REPO_NAME = os.environ.get("HF_REPO", "evs-scene-extrapolation-demo")
api = HfApi(token=os.environ["HF_TOKEN"])
who = api.whoami()["name"]
repo_id = f"{who}/{REPO_NAME}"
api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=True)
# upload comparisons + README (skip the large per-model raw mp4s and .meta to keep it lean)
api.upload_folder(folder_path=os.path.join(OUT, "compare"), path_in_repo="compare",
                  repo_id=repo_id, repo_type="dataset")
if os.path.exists(os.path.join(OUT, "README.md")):
    api.upload_file(path_or_fileobj=os.path.join(OUT, "README.md"), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset")
print(f"UPLOADED -> https://huggingface.co/datasets/{repo_id}")
