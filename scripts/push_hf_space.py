"""Push the staged hf_space/ bundle to a HuggingFace static Space.

Auth: run `huggingface-cli login` (writes ~/.cache/huggingface/token) OR set HF_TOKEN — do NOT
paste the token into chat. Then:  python scripts/push_hf_space.py  [--name mcsdf-viz] [--public]
"""
import os, argparse
from huggingface_hub import HfApi, create_repo, upload_folder

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="mcsdf-viz")
ap.add_argument("--public", action="store_true", help="make the Space public (default private)")
ap.add_argument("--bundle", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_space"))
args = ap.parse_args()

api = HfApi()
who = api.whoami()["name"]
repo_id = f"{who}/{args.name}"
create_repo(repo_id, repo_type="space", space_sdk="static", private=not args.public, exist_ok=True)
upload_folder(folder_path=args.bundle, repo_id=repo_id, repo_type="space",
              commit_message="MCSDF viz: architecture + RE10K inference (step 2200)")
print(f"DONE -> https://huggingface.co/spaces/{repo_id}  ({'public' if args.public else 'private'})")
