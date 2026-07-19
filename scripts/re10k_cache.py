"""RealEstate10K (pixelSplat .torch shard) -> MCSDF cached clips.

Manifest-driven and shardable across GPUs. Per scene: smooth out-and-back schedule (forward
then retrace -> within-window revisit with real GT), single pose<->depth scale estimate
(RE10K poses are up to scale), world point memory from the forward leg, render
control/mask/knownness/slots, VAE-encode, one cache .pt per scene. Poses are OpenCV w2c.

Parallel:  for i in 0..7:  CUDA_VISIBLE_DEVICES=$i python re10k_cache.py \
             --manifest data/re10k/manifest.json --shard $i --nshards 8 &
"""
import os, sys, json, argparse, numpy as np, torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch.nn.functional as Fn
import torchvision
from torchvision.transforms.functional import resize as tvresize
from mcsdf import model as M, mem_data as MD
from mcsdf.world_memory import PointMemory, render, knownness_field

W, H, N = 832, 480, 81
TH, TW = H // 16, W // 16


def decode_rgb(scene, i):
    img = torchvision.io.decode_jpeg(scene["images"][i])
    return tvresize(img, [H, W], antialias=True).float() / 127.5 - 1.0

def K_pix(scene):
    fx, fy, cx, cy = scene["cameras"][0, :4].tolist()
    return np.array([[fx * W, 0, cx * W], [0, fy * H, cy * H], [0, 0, 1]], np.float64)

def c2w_of(scene, i):
    w2c = scene["cameras"][i, 6:18].reshape(3, 4).numpy().astype(np.float64)
    M4 = np.eye(4); M4[:3] = w2c
    return np.linalg.inv(M4)

def out_and_back(F, n_out):
    stride = max(1, (F - 1) // max(n_out - 1, 1))
    fwd = [min(stride * i, F - 1) for i in range(n_out)]
    sch = fwd + fwd[::-1][1:]
    return (sch + [sch[-1]] * max(0, N - len(sch)))[:N]

@torch.no_grad()
def estimate_scale(depth, c2w, K):
    """Find scalar s (pose->depth units) by cross-view depth consistency (coarse 1D log-search)."""
    n = depth.shape[0]; pairs = [(0, n // 3), (n // 3, 2 * n // 3), (0, n - 1)]
    best_s, best_e = 1.0, 1e9
    for s in np.logspace(-1.5, 2.0, 18):
        errs = []
        for a, b in pairs:
            ca = c2w[a].copy(); ca[:3, 3] *= s; cb = c2w[b].copy(); cb[:3, 3] *= s
            pts, uv, val = MD.backproject(depth[a], ca, K)
            uvb, zb = MD.project(pts[val], cb, K, W, H)
            u = uvb[:, 0].round().long(); v = uvb[:, 1].round().long()
            m = (zb > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if m.sum() < 50: continue
            zref = depth[b].reshape(-1)[v[m] * W + u[m]]
            errs.append(float(((zb[m] - zref).abs() / zref.clamp(min=0.1)).median()))
        e = np.mean(errs) if errs else 1e9
        if e < best_e: best_e, best_s = e, s
    return best_s

@torch.no_grad()
def cache_scene(scene, pipe, depth, ctx, args, dev):
    F = len(scene["cameras"])
    sched = out_and_back(F, args.n_out)
    c2w = np.stack([c2w_of(scene, i) for i in range(F)]); K = K_pix(scene)
    obs = list(range(0, args.n_out, args.obs_stride))
    obs_fr = [sched[p] for p in obs]
    imgs = torch.stack([decode_rgb(scene, i) for i in obs_fr]).to(dev)
    dep = depth.infer_tensor(imgs).to(dev)
    s = estimate_scale(dep, c2w[obs_fr], K)
    c2w_s = c2w.copy(); c2w_s[:, :3, 3] *= s
    mem = PointMemory(voxel=args.voxel, device=dev)
    for j, fi in enumerate(obs_fr):
        pts, uv, val = MD.backproject(dep[j], c2w_s[fi], K)
        mem.write(pts[val], imgs[j].permute(1, 2, 0).reshape(-1, 3)[val],
                  cam_center=c2w_s[fi][:3, 3], provenance=1.0)
    ctrl = torch.zeros(3, N, H, W); mask = torch.ones(1, N, H, W)
    lat_src = [min(4 * i, N - 1) for i in range((N - 1) // 4 + 1)]
    kc, kn, kd, kx = [], [], [], []
    for p, fi in enumerate(sched):
        r = render(mem, c2w_s[fi], K, W, H, splat=2)
        ctrl[:, p] = r["rgb"].cpu(); mask[0, p] = (1 - r["cover"]).cpu()
        if p in lat_src: kc.append(r["cover"]); kn.append(r["count"]); kd.append(r["ndir"]); kx.append(r["xyz"])
    kf, xf, cf = [], [], []
    for cov, cnt, nd, xyz in zip(kc, kn, kd, kx):
        kf.append(knownness_field({"cover": cov, "count": cnt, "ndir": nd, "prov": cov}, TH, TW)[0])
        xf.append(Fn.adaptive_avg_pool2d(xyz[None], (TH, TW))[0])
        cf.append(torch.tanh(Fn.adaptive_avg_pool2d(cnt[None, None], (TH, TW))[0, 0] / 6.0))
    k_tok = torch.stack(kf); Xtok = torch.stack(xf).permute(0, 2, 3, 1); r_conf = torch.stack(cf)
    slot_P, slot_F, slot_conf, _ = mem.to_slots(coarse=5 * args.voxel, max_slots=4096)
    vid = torch.stack([decode_rgb(scene, sched[p]) for p in range(N)]).permute(1, 0, 2, 3).to(dev)
    x0 = M.vae_encode(pipe, vid)
    vace_context = M.build_vace_context(pipe, ctrl.to(dev), mask.to(dev))
    z_mem = M.vae_encode(pipe, ctrl.to(dev)); ref = vid[:, 0].cpu()
    return {"x0": x0.cpu(), "vace_context": vace_context.cpu(), "k_tok": k_tok.cpu(),
            "z_mem": z_mem.cpu(), "ref": ref, "Xtok": Xtok.cpu(), "r_conf": r_conf.cpu(),
            "slot_P": slot_P.cpu(), "slot_F": slot_F.cpu(), "slot_conf": slot_conf.cpu(),
            "context": ctx, "sched": sched, "turn": args.n_out - 1, "scale": float(s),
            "W": W, "H": H, "N": N, "th": TH, "tw": TW, "clip": scene["key"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="data/re10k/cache")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n_out", type=int, default=41); ap.add_argument("--obs_stride", type=int, default=4)
    ap.add_argument("--voxel", type=float, default=0.05)
    args = ap.parse_args()
    dev = "cuda"; os.makedirs(args.out, exist_ok=True)
    man = [m for i, m in enumerate(json.load(open(args.manifest))) if i % args.nshards == args.shard]
    print(f"[shard {args.shard}/{args.nshards}] {len(man)} clips assigned", flush=True)

    pipe = M.load_pipe(kind="vace13b", device=dev); pipe.text_encoder.to(dev)
    depth = MD.MetricDepth(device=dev, repo="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf")
    ctx = M.encode_prompt(pipe, "a photorealistic indoor real-estate walkthrough, smooth camera").cpu()

    # group by shard file to avoid reloading
    by_shard = {}
    for m in man: by_shard.setdefault(m["shard_path"], []).append(m["key"])
    done = 0
    for sp, keys in by_shard.items():
        try:
            shard = {sc["key"]: sc for sc in torch.load(sp, map_location="cpu", weights_only=False)}
        except Exception as e:
            print(f"bad shard {sp}: {e}", flush=True); continue
        for key in keys:
            outp = f"{args.out}/{key}.pt"
            if os.path.exists(outp): done += 1; continue
            if key not in shard: continue
            try:
                torch.save(cache_scene(shard[key], pipe, depth, ctx, args, dev), outp)
                done += 1
                if done % 10 == 0: print(f"[shard {args.shard}] cached {done}/{len(man)}", flush=True)
            except Exception as e:
                print(f"skip {key}: {type(e).__name__} {str(e)[:80]}", flush=True)
    print(f"[shard {args.shard}] DONE {done} clips", flush=True)


if __name__ == "__main__":
    main()
