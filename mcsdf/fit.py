"""Overfit MCSDF (Wan2.1-VACE-1.3B) on cached CARLA clips.

Trains dit + vace with per-token world-space-knownness Diffusion Forcing:
  * cleanness K = knownness k in [0,1]  (high -> content is in world memory)
  * training schedule: global mean tbar, spread along K (AsyncPatch: never i.i.d per token)
  * flow-match velocity target v = noise - x0, loss up-weighted on UNKNOWN tokens (generation)
Known content enters via the VACE control branch (reprojected memory); the per-token noise
tells the model where it may trust that content vs. must generate.
"""
import os, sys, time, argparse, numpy as np, torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK = os.environ.get("MCSDF_WORK", "/DATA/lulin/evs_work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from mcsdf import model as M

def up2(t):  # [F,th,tw] -> [F,2th,2tw]
    return t.repeat_interleave(2, -2).repeat_interleave(2, -1)

def to_img(x):
    return (((x.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy()).astype(np.uint8)


@torch.no_grad()
def sample(pipe, cache, lam=0.9, steps=24, seed=0):
    """Per-token DF flow sampler. Known tokens start from the reprojected-memory latent at a
    low noise ceiling; unknown tokens from full noise. Integrate u: 1 -> 0."""
    dev = pipe.device
    x0 = cache["x0"].to(dev).float()[None]                     # [1,16,21,60,104] (only for shape)
    vace = cache["vace_context"].to(dev); ctx = cache["context"].to(dev)
    C, F, h, w = x0.shape[1], x0.shape[2], x0.shape[3], x0.shape[4]
    th, tw = cache["th"], cache["tw"]; L = F * th * tw
    K = cache["k_tok"].to(dev).clamp(0, 1)                     # [F,th,tw] cleanness
    Klat = up2(K)[None, None].expand(1, C, F, h, w)
    z_mem = vace[:, :16].float()                              # inactive = VAE-enc known content
    Tceil = (1 - lam * K)                                     # per-token noise ceiling [F,th,tw]
    Tlat = up2(Tceil)[None, None].expand(1, C, F, h, w).clone()
    g = torch.Generator(device=dev).manual_seed(seed)
    noise = torch.randn(x0.shape, generator=g, device=dev)
    x = (1 - Tlat) * z_mem + Tlat * noise                     # init: known from memory, unknown noise
    us = torch.linspace(1, 0, steps + 1, device=dev)
    for i in range(steps):
        u, un = us[i], us[i + 1]
        t_tok = torch.minimum(torch.full_like(K, u), Tceil)   # per-token level at this step
        tlat = up2(t_tok)[None, None].expand(1, C, F, h, w)
        pred = M.mcsdf_forward(pipe, x.to(torch.bfloat16), (t_tok.reshape(1, L) * 1000),
                               ctx, vace_context=vace)         # velocity = noise - x0
        # euler step on the tokens still above their floor
        tn_tok = torch.minimum(torch.full_like(K, un), Tceil)
        dt = (up2(tn_tok - t_tok))[None, None].expand(1, C, F, h, w)
        x = x + dt * pred.float()
    return x                                                  # x0 estimate [1,16,21,60,104]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="traj_01,traj_02")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--viz_every", type=int, default=100)
    ap.add_argument("--unknown_w", type=float, default=3.0, help="loss weight on unknown tokens")
    ap.add_argument("--tag", default="fit")
    args = ap.parse_args()
    dev = "cuda"

    pipe = M.load_pipe(device=dev)
    pipe.dit.train(); pipe.vace.train()
    for p in pipe.text_encoder.parameters(): p.requires_grad_(False)
    params = [p for p in pipe.dit.parameters()] + [p for p in pipe.vace.parameters()]
    for p in params: p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    n_train = sum(p.numel() for p in params if p.requires_grad)
    print(f"trainable params: {n_train/1e9:.2f}B")

    caches = {c: torch.load(f"{WORK}/cache/{c}.pt") for c in args.clips.split(",")}
    order = list(caches.keys())
    os.makedirs(f"{WORK}/runs", exist_ok=True)

    ema = None; t0 = time.time()
    for step in range(1, args.steps + 1):
        clip = order[step % len(order)]
        c = caches[clip]
        x0 = c["x0"].to(dev).float()[None]                    # [1,16,21,60,104]
        vace = c["vace_context"].to(dev); ctx = c["context"].to(dev)
        C, F, h, w = x0.shape[1:]; th, tw = c["th"], c["tw"]; L = F * th * tw
        K = c["k_tok"].to(dev).clamp(0, 1)                     # cleanness [F,th,tw]

        # DF schedule: global mean tbar, spread along knownness (25% plain per-frame for in-dist)
        if torch.rand(1).item() < 0.25:
            tf = torch.rand(F, 1, 1, device=dev).expand(F, th, tw)
            t_tok = tf.clone()
        else:
            tbar = torch.rand(1, device=dev)
            spread = torch.minimum(tbar, 1 - tbar)
            t_tok = (tbar + spread * (1 - 2 * K) + 0.02 * torch.randn_like(K)).clamp(0.0, 1.0)

        t_lat = up2(t_tok)[None, None].expand(1, C, F, h, w)
        noise = torch.randn_like(x0)
        x_t = ((1 - t_lat) * x0 + t_lat * noise).to(torch.bfloat16)
        v = noise - x0
        pred = M.mcsdf_forward(pipe, x_t, (t_tok.reshape(1, L) * 1000), ctx,
                               vace_context=vace, grad_ckpt=True)
        # per-token loss, upweight unknown (K low) to push generation
        wtok = 1.0 + (args.unknown_w - 1.0) * (1 - K)          # [F,th,tw]
        wlat = up2(wtok)[None, None].expand(1, C, F, h, w)
        loss = ((pred.float() - v) ** 2 * wlat).mean() / wlat.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

        L_ = float(loss); ema = L_ if ema is None else 0.9 * ema + 0.1 * L_
        if step % 10 == 0:
            print(f"step {step:4d} [{clip}] loss {L_:.4f} ema {ema:.4f} "
                  f"{(time.time()-t0)/step:.2f}s/it mem {torch.cuda.max_memory_allocated()/1e9:.0f}GB", flush=True)
        if step % args.viz_every == 0 or step == args.steps:
            pipe.dit.eval(); pipe.vace.eval()
            for cl in order:
                xhat = sample(pipe, caches[cl], lam=0.9, steps=24)
                vid = M.vae_decode(pipe, xhat[0])              # [3,N,H,W]
                cols = [to_img(vid[:, i]) for i in [0, 20, 40, 60, 80]]
                Image.fromarray(np.concatenate(cols, 1)).save(
                    f"{WORK}/runs/{args.tag}_{cl}_step{step}.png")
            pipe.dit.train(); pipe.vace.train()
            torch.save({"dit": pipe.dit.state_dict(), "vace": pipe.vace.state_dict(), "step": step},
                       f"{WORK}/runs/{args.tag}_ckpt.pt")
            print(f"  [viz+ckpt @ {step}]", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
