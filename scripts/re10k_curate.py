"""Curate a ~1000-clip RealEstate10K subset from the pixelSplat train shards.

Streams shards from HF (yiren-lu/re10k_pixelsplat, train split), scores each scene by frame
count and camera-motion extent, keeps good scenes, and writes a reproducible manifest
(train/val split). scripts/re10k_cache.py then materialises exactly this manifest.
"""
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = "yiren-lu/re10k_pixelsplat"


def scene_motion(cameras):
    """camera-center displacement extent (normalized RE10K units)."""
    c = []
    for i in range(len(cameras)):
        w2c = cameras[i, 6:18].reshape(3, 4).numpy().astype(np.float64)
        R, t = w2c[:, :3], w2c[:, 3]
        c.append(-R.T @ t)
    c = np.stack(c)
    return float(np.linalg.norm(c - c[0], axis=1).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--max_shards", type=int, default=140)
    ap.add_argument("--min_frames", type=int, default=46)
    ap.add_argument("--motion_lo", type=float, default=0.3, help="skip near-static scenes")
    ap.add_argument("--motion_hi", type=float, default=8.0, help="skip runaway trajectories")
    ap.add_argument("--val", type=int, default=50)
    ap.add_argument("--shards_dir", default="data/re10k/shards")
    ap.add_argument("--out", default="data/re10k/manifest.json")
    args = ap.parse_args()
    os.makedirs(args.shards_dir, exist_ok=True)
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    shards = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset")
                    if f.startswith("train/") and f.endswith(".torch"))[:args.max_shards]
    print(f"scanning up to {len(shards)} train shards for {args.target} clips", flush=True)

    picked = []
    for sf in shards:
        if len(picked) >= args.target: break
        p = hf_hub_download(REPO, sf, repo_type="dataset", local_dir=args.shards_dir)
        try:
            shard = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"  bad shard {sf}: {e}"); continue
        for scene in shard:
            F = len(scene["cameras"])
            if F < args.min_frames: continue
            m = scene_motion(scene["cameras"])
            if not (args.motion_lo <= m <= args.motion_hi): continue
            picked.append({"shard": os.path.basename(sf), "shard_path": p, "key": scene["key"],
                           "frames": F, "motion": round(m, 3)})
            if len(picked) >= args.target: break
        print(f"  {os.path.basename(sf)}: picked total {len(picked)}", flush=True)

    np.random.default_rng(0).shuffle(picked)
    val = picked[:args.val]; train = picked[args.val:]
    for m in train: m["split"] = "train"
    for m in val: m["split"] = "val"
    allm = train + val
    json.dump(allm, open(args.out, "w"), indent=1)
    print(f"manifest: {len(allm)} clips ({len(train)} train / {len(val)} val) -> {args.out}", flush=True)
    print(f"frames med {np.median([m['frames'] for m in allm]):.0f}  motion med {np.median([m['motion'] for m in allm]):.2f}")


if __name__ == "__main__":
    main()
