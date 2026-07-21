"""Localize WHY samples look bad: model vs sampler vs conditioning.

For one training clip, compare (per frame):
  GT                          decode(x0)
  recon@t=0.3 (SDEdit)        noise GT to t=0.3, denoise UNIFORM per-token, full cond -> can it
  recon@t=0.6 (SDEdit)        denoise ability at higher noise
  full sampler                the deployed per-token-knownness + memory sampler
If recon@t=0.3 is sharp but the full sampler is blurry -> the sampler/schedule is the culprit.
If recon@t=0.3 is already blurry -> the model/conditioning/VAE path is the culprit.
"""
import os, sys, argparse, numpy as np, torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from mcsdf import model as M
from mcsdf.sampling import up2, to_img, prep_cond, fwd, sample

def psnr(a, b):
    m = np.mean((a.astype(float) - b.astype(float)) ** 2); return 99.0 if m < 1e-6 else 10 * np.log10(255**2 / m)

@torch.no_grad()
def sdedit(pipe, d, t0, steps=16):
    """Noise GT x0 to level t0, denoise with UNIFORM per-token timestep + full conditioning."""
    x0 = d["x0"]; C, F, h, w = x0.shape[1:]; th, tw = d["th"], d["tw"]; L = F * th * tw
    x = (1 - t0) * x0 + t0 * torch.randn_like(x0)
    us = torch.linspace(t0, 0, steps + 1, device=x0.device)
    for i in range(steps):
        tok = torch.full((1, L), float(us[i]) * 1000, device=x0.device)
        pred = fwd(pipe, d, x.to(torch.bfloat16), tok, grad_ckpt=False)
        x = x + (us[i + 1] - us[i]) * pred.float()
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True); ap.add_argument("--ckpt", default="/tmp/diag_ckpt.pt")
    ap.add_argument("--frames", default="0,20,40"); ap.add_argument("--out", default="runs/re10k_i2v14b/diag.png")
    args = ap.parse_args()
    dev = "cuda"
    pipe = M.load_pipe(kind="i2v14b", device=dev); pipe.text_encoder.to("cpu")
    M.attach_mem(pipe, slot_feat=3, tok_feat=16, every=5); M.add_lora(pipe, rank=32, kind="i2v14b")
    ck = torch.load(args.ckpt, map_location="cpu")
    pipe.dit.load_state_dict(ck["lora"], strict=False); pipe._mem_mods.load_state_dict(ck["mem_mods"])
    pipe.dit.eval(); pipe._mem_mods.eval()
    print(f"ckpt step {ck.get('step')}", flush=True)

    d = prep_cond(pipe, torch.load(args.clip), dev)
    gt = M.vae_decode(pipe, d["x0"][0])
    r03 = M.vae_decode(pipe, sdedit(pipe, d, 0.3)[0])
    r06 = M.vae_decode(pipe, sdedit(pipe, d, 0.6)[0])
    samp = M.vae_decode(pipe, sample(pipe, d, lam=0.95, steps=24)[0])
    frs = [int(x) for x in args.frames.split(",")]
    rows = []
    for f in frs:
        row = [to_img(gt[:, f]), to_img(r03[:, f]), to_img(r06[:, f]), to_img(samp[:, f])]
        rows.append(np.concatenate(row, 1))
        print(f"frame {f}: PSNR recon@.3={psnr(to_img(r03[:,f]),to_img(gt[:,f])):.1f}  "
              f"recon@.6={psnr(to_img(r06[:,f]),to_img(gt[:,f])):.1f}  "
              f"sampler={psnr(to_img(samp[:,f]),to_img(gt[:,f])):.1f}", flush=True)
    Image.fromarray(np.concatenate(rows, 0)).save(args.out)
    print(f"saved {args.out}  cols: GT | recon@t=.3 | recon@t=.6 | full sampler", flush=True)

if __name__ == "__main__":
    main()
