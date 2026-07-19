"""Out-and-back revisit + ablation eval for the trained I2V-14B + 3D-RoPE MCSDF.

Isolates whether the geometry memory (3D-RoPE cross-attn + shortcut) actually contributes,
on the same (training-set) data, by ablating the memory modules ON vs OFF at inference:

  * reconstruction PSNR vs GT, split into FORWARD leg vs RETURN leg (the revisit).
  * self-consistency: PSNR between the generated forward frame and the generated return frame
    at the SAME pose (GT-free) -> does it render the same thing on revisit?

Memory is built from forward-leg observations only; the return leg's poses are seen but are
NOT the I2V reference frame -> reconstructing them well can only come from the memory read.
"""
import os, sys, argparse, numpy as np, torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK = os.environ.get("MCSDF_WORK", "/DATA/lulin/evs_work")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from mcsdf import model as M, mem_data as MD
from mcsdf.sampling import prep_cond, sample, to_img as _toimg

def psnr(a, b):
    m = np.mean((a.astype(float) - b.astype(float)) ** 2); return 99.0 if m < 1e-6 else 10 * np.log10(255**2 / m)

def to_img(x):
    return (((x.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy()).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="traj_01_ob")
    ap.add_argument("--ckpt", default=f"{WORK}/runs/i2v14b_rope_ckpt.pt")
    ap.add_argument("--lora", type=int, default=32); ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--hard", type=float, default=0.0)
    args = ap.parse_args()
    dev = "cuda"

    pipe = M.load_pipe(kind="i2v14b", device=dev); pipe.text_encoder.to("cpu")
    M.attach_mem(pipe, slot_feat=3, tok_feat=16, every=args.every)
    M.add_lora(pipe, rank=args.lora, kind="i2v14b")
    ck = torch.load(args.ckpt, map_location="cpu")
    pipe.dit.load_state_dict(ck["lora"], strict=False)
    pipe._mem_mods.load_state_dict(ck["mem_mods"])
    pipe.dit.eval(); pipe._mem_mods.eval()
    print(f"loaded ckpt @ step {ck.get('step')}", flush=True)

    c = torch.load(f"{WORK}/cache/{args.clip}.pt")
    sched = c["sched"]; turn = c["turn"]; W, H = c["W"], c["H"]
    d = prep_cond(pipe, c, dev)
    frame_dir = f"{WORK}/frames/{args.clip.replace('_ob','')}"
    gt = MD.load_frames(frame_dir, sched, W, H, dev)              # [N,3,H,W] GT along schedule

    outs = {}
    for name, use_mem in [("mem_ON", True), ("mem_OFF", False)]:
        dd = dict(d)
        if not use_mem: dd["mem"] = None                          # ablate the geometry memory
        xhat = sample(pipe, dd, lam=args.lam, steps=24, hard=args.hard)
        vid = M.vae_decode(pipe, xhat[0])                         # [3,N,H,W]
        outs[name] = vid
        # per-frame PSNR vs GT, split forward/return
        pf, pr = [], []
        for i in range(len(sched)):
            p = psnr(to_img(vid[:, i]), to_img(gt[i]))
            (pf if i <= turn else pr).append(p)
        print(f"[{name}] recon PSNR  forward {np.mean(pf):.2f}  RETURN(revisit) {np.mean(pr):.2f}", flush=True)

    # self-consistency: forward pos vs return pos at the SAME world pose (GT-free)
    pos_of = {}; pairs = []
    for p, fi in enumerate(sched):
        if fi in pos_of and p > turn: pairs.append((pos_of[fi], p))
        elif p <= turn: pos_of[fi] = p
    for name in outs:
        sc = [psnr(to_img(outs[name][:, a]), to_img(outs[name][:, b])) for a, b in pairs]
        print(f"[{name}] self-consistency fwd-vs-return @ same pose: {np.mean(sc):.2f} dB ({len(pairs)} pairs)", flush=True)

    # viz: rows = GT / mem_ON / mem_OFF, cols = a few forward + return frames
    show = [0, turn // 2, turn, turn + (len(sched) - turn) // 2, len(sched) - 1]
    rows = [np.concatenate([to_img(gt[i]) for i in show], 1),
            np.concatenate([to_img(outs["mem_ON"][:, i]) for i in show], 1),
            np.concatenate([to_img(outs["mem_OFF"][:, i]) for i in show], 1)]
    Image.fromarray(np.concatenate(rows, 0)).save(f"{WORK}/runs/revisit_{args.clip}.png")
    print(f"saved {WORK}/runs/revisit_{args.clip}.png  (rows: GT | mem_ON | mem_OFF; "
          f"cols: fwd0, fwd{turn//2}, turn{turn}, ret, ret-end)", flush=True)


if __name__ == "__main__":
    main()
