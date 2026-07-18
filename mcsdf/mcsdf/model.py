"""Memory-Conditioned Scene Diffusion Forcing — model layer on Wan2.1-VACE-1.3B (diffsynth 2.0.17).

Two conditioning channels, both driven by the SAME world-space knownness field:
  1. VACE control: reprojected memory image + (1-known) mask -> vace_context (reuse known content).
  2. Per-token Diffusion-Forcing timestep: known tokens denoise from low noise, unknown from high.

We bypass the stock pipeline's scalar-timestep model_fn and run the DiT with an arbitrary
per-token t_mod [B,L,6,dim] (the DiTBlock `has_seq` path), adding VACE hints at the mapped layers.
"""
import os
import torch
from einops import rearrange
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig, WanVideoUnit_PromptEmbedder
from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d

# path to the downloaded Wan2.1-VACE-1.3B checkpoint dir (override with $MCSDF_VACE)
BASE = os.environ.get("MCSDF_VACE", "/DATA/lulin/ckpts/Wan2.1-VACE-1.3B")


def load_pipe(device="cuda", dtype=torch.bfloat16):
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=dtype, device=device,
        model_configs=[ModelConfig(path=f"{BASE}/diffusion_pytorch_model.safetensors"),
                       ModelConfig(path=f"{BASE}/models_t5_umt5-xxl-enc-bf16.pth"),
                       ModelConfig(path=f"{BASE}/Wan2.1_VAE.pth")],
        tokenizer_config=ModelConfig(path=f"{BASE}/google/umt5-xxl/"))
    pipe.scheduler.set_timesteps(1000, training=True)
    return pipe


@torch.no_grad()
def encode_prompt(pipe, prompt):
    return WanVideoUnit_PromptEmbedder().encode_prompt(pipe, prompt)          # [1,Lc,dim]


@torch.no_grad()
def vae_encode(pipe, video):                                                 # video [3,T,H,W] in [-1,1]
    lat = pipe.vae.encode([video.to(pipe.torch_dtype)], device=pipe.device)  # -> [1,16,Tl,h,w]
    lat = lat[0] if isinstance(lat, list) else lat
    return lat[0].to(pipe.torch_dtype)                                       # squeeze batch -> [16,Tl,h,w]


@torch.no_grad()
def vae_decode(pipe, latent):                                               # latent [16,Tl,h,w]
    dec = pipe.vae.decode([latent.to(pipe.torch_dtype)], device=pipe.device) # -> [1,3,T,H,W]
    dec = dec[0] if isinstance(dec, list) else dec
    return dec[0].float()                                                    # squeeze batch -> [3,T,H,W]


@torch.no_grad()
def build_vace_context(pipe, control_video, mask):
    """control_video [3,T,H,W] in [-1,1] (reprojected memory), mask [1,T,H,W] in {0,1}
    (1 = unknown/generate). Returns vace_context [1,96,Tl,h,w]."""
    dt, dev = pipe.torch_dtype, pipe.device
    cv = control_video[None].to(dt).to(dev)                                  # [1,3,T,H,W]
    m = mask[None].to(dt).to(dev)                                            # [1,1,T,H,W]
    inactive = cv * (1 - m)                                                  # known content
    reactive = cv * m                                                        # unknown region (~0)
    inactive = pipe.vae.encode(inactive, device=dev).to(dt)
    reactive = pipe.vae.encode(reactive, device=dev).to(dt)
    vace_video_latents = torch.cat((inactive, reactive), dim=1)             # [1,32,Tl,h,w]
    mask_lat = rearrange(m[0, 0], "T (H P) (W Q) -> 1 (P Q) T H W", P=8, Q=8)
    mask_lat = torch.nn.functional.interpolate(
        mask_lat, size=((mask_lat.shape[2] + 3) // 4, mask_lat.shape[3], mask_lat.shape[4]),
        mode="nearest-exact")                                               # [1,64,Tl,h,w]
    return torch.cat((vace_video_latents, mask_lat), dim=1)                 # [1,96,Tl,h,w]


def mcsdf_forward(pipe, x, tok_ts, context, vace_context=None, vace_scale=1.0,
                  grad_ckpt=False):
    """x [1,16,Tl,h,w] noisy latent, tok_ts [1,L] per-token timestep in [0,1000].
    Returns flow prediction [1,16,Tl,h,w]."""
    dit = pipe.dit
    B = x.shape[0]
    # patch-embed (Conv3d stride (1,2,2)) then flatten to tokens [B,L,dim]
    xe = dit.patch_embedding(x.to(dit.patch_embedding.weight.dtype))        # [B,dim,f,h,w]
    f, h, w = xe.shape[2], xe.shape[3], xe.shape[4]
    x = xe.flatten(2).transpose(1, 2)                                       # [B,L,dim] order (f h w)
    L = f * h * w
    dim = dit.dim
    # per-token timestep -> per-token t (head) and t_mod (blocks)
    temb = sinusoidal_embedding_1d(dit.freq_dim, tok_ts.reshape(-1)).to(x.dtype)
    t = dit.time_embedding(temb).view(B, L, dim)                            # [B,L,dim]
    t_mod = dit.time_projection(t).unflatten(2, (6, dim))                   # [B,L,6,dim]
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(L, 1, -1).to(x.device)
    context = dit.text_embedding(context.to(x.dtype))                      # [B,Lc,4096]->[B,Lc,dim]
    vace_hints = None
    if vace_context is not None:
        vace_hints = pipe.vace(x, vace_context.to(x.dtype), context, t_mod, freqs,
                               use_gradient_checkpointing=grad_ckpt)
    mapping = pipe.vace.vace_layers_mapping if vace_context is not None else {}
    for bid, block in enumerate(dit.blocks):
        if grad_ckpt:
            x = torch.utils.checkpoint.checkpoint(block, x, context, t_mod, freqs, use_reentrant=False)
        else:
            x = block(x, context, t_mod, freqs)
        if vace_hints is not None and bid in mapping:
            x = x + vace_hints[mapping[bid]] * vace_scale
    x = dit.head(x, t)                                                      # per-token t
    x = dit.unpatchify(x, (f, h, w))
    return x
