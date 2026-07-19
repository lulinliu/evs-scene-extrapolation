"""Memory-Conditioned Scene Diffusion Forcing — model layer.

Supports TWO Wan2.1 backbones so the memory mechanism can be compared head to head:
  * VACE  — known content enters via the control branch (vace_video + mask); the reprojected
            memory is injected as additive hints at the vace layers.
  * I2V   — known content enters via the image-conditioning concat (y) + CLIP; per-region
            reuse relies on latent-init + per-token noise (no control branch). This is the
            weaker-binding path by construction and the honest I2V baseline.

Both run the DiT with an arbitrary per-token timestep t_mod [B,L,6,dim] (the DiTBlock
`has_seq` path) — that is the Diffusion-Forcing knownness actuator, shared by both backbones.
"""
import os, glob
import torch
from einops import rearrange
from diffsynth.pipelines.wan_video import (WanVideoPipeline, ModelConfig,
                                           WanVideoUnit_PromptEmbedder)
from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d

CKPTS = {
    "vace13b": os.environ.get("MCSDF_VACE13B", "/DATA/lulin/ckpts/Wan2.1-VACE-1.3B"),
    "vace14b": os.environ.get("MCSDF_VACE14B", "/DATA/lulin/ckpts/Wan2.1-VACE-14B"),
    "i2v14b":  os.environ.get("MCSDF_I2V14B",  "/DATA/lulin/ckpts/Wan2.1-I2V-14B-480P"),
}


def _cfgs(base, kind):
    dit = sorted(glob.glob(f"{base}/diffusion_pytorch_model*.safetensors")) or \
          sorted(glob.glob(f"{base}/*.safetensors"))
    t5 = glob.glob(f"{base}/models_t5*.pth")
    vae = glob.glob(f"{base}/Wan2.1_VAE*.pth") or glob.glob(f"{base}/*VAE*.pth")
    m = [ModelConfig(path=dit if len(dit) > 1 else dit[0]),
         ModelConfig(path=t5[0]), ModelConfig(path=vae[0])]
    if kind == "i2v14b":
        clip = glob.glob(f"{base}/models_clip*.pth")
        if clip:
            m.append(ModelConfig(path=clip[0]))
    return m


def load_pipe(kind="vace13b", device="cuda", dtype=torch.bfloat16):
    base = CKPTS[kind]
    tok = ModelConfig(path=f"{base}/google/umt5-xxl/")
    pipe = WanVideoPipeline.from_pretrained(torch_dtype=dtype, device=device,
                                            model_configs=_cfgs(base, kind), tokenizer_config=tok)
    pipe.scheduler.set_timesteps(1000, training=True)
    pipe._mcsdf_kind = kind
    return pipe


# ---------------------------------------------------------------- conditioning builders
@torch.no_grad()
def encode_prompt(pipe, prompt):
    return WanVideoUnit_PromptEmbedder().encode_prompt(pipe, prompt)


@torch.no_grad()
def vae_encode(pipe, video):                                   # [3,T,H,W] in [-1,1]
    lat = pipe.vae.encode([video.to(pipe.torch_dtype)], device=pipe.device)
    lat = lat[0] if isinstance(lat, list) else lat
    return lat[0].to(pipe.torch_dtype)                         # [16,Tl,h,w]


@torch.no_grad()
def vae_decode(pipe, latent):
    dec = pipe.vae.decode([latent.to(pipe.torch_dtype)], device=pipe.device)
    dec = dec[0] if isinstance(dec, list) else dec
    return dec[0].float()                                      # [3,T,H,W]


@torch.no_grad()
def build_vace_context(pipe, control_video, mask):
    """control_video [3,T,H,W], mask [1,T,H,W] (1=unknown) -> vace_context [1,96,Tl,h,w]."""
    dt, dev = pipe.torch_dtype, pipe.device
    cv = control_video[None].to(dt).to(dev); m = mask[None].to(dt).to(dev)
    inactive = pipe.vae.encode(cv * (1 - m), device=dev).to(dt)
    reactive = pipe.vae.encode(cv * m, device=dev).to(dt)
    vlat = torch.cat((inactive, reactive), dim=1)
    mlat = rearrange(m[0, 0], "T (H P) (W Q) -> 1 (P Q) T H W", P=8, Q=8)
    mlat = torch.nn.functional.interpolate(
        mlat, size=((mlat.shape[2] + 3) // 4, mlat.shape[3], mlat.shape[4]), mode="nearest-exact")
    return torch.cat((vlat, mlat), dim=1)


@torch.no_grad()
def build_i2v_cond(pipe, ref_image, num_frames, H, W):
    """Standard I2V conditioning: first frame given. ref_image [3,H,W] in [-1,1].
    Returns y [1,20,Tl,h,w] and clip_feature. Memory reuse for I2V is via latent-init, not y."""
    dt, dev = pipe.torch_dtype, pipe.device
    img = ref_image[None].to(dt).to(dev)                       # [1,3,H,W]
    clip = pipe.image_encoder.encode_image([img]).to(dt) if pipe.image_encoder else None  # 4D per elem
    msk = torch.ones(1, num_frames, H // 8, W // 8, device=dev)
    msk[:, 1:] = 0
    vae_input = torch.cat([img.transpose(0, 1),
                           torch.zeros(3, num_frames - 1, H, W, device=dev)], dim=1)
    msk = torch.cat([torch.repeat_interleave(msk[:, 0:1], 4, dim=1), msk[:, 1:]], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, H // 8, W // 8).transpose(1, 2)[0]
    y = pipe.vae.encode([vae_input.to(dt)], device=dev)[0].to(dt)
    y = torch.cat([msk, y]).unsqueeze(0)
    return y, clip


# ---------------------------------------------------------------- unified per-token forward
def attach_mem(pipe, slot_feat=3, tok_feat=16, every=5, md=None, mheads=None):
    """Create per-layer MemoryRead modules (geometry-keyed cross-attn + shortcut) on the pipe.
    md defaults to the full model dim (full-capacity read); pass a smaller md to economise."""
    from .mem3d import MemoryRead
    dim = pipe.dit.dim
    heads = pipe.dit.blocks[0].self_attn.num_heads
    md = md or dim
    mheads = mheads or heads
    layers = list(range(0, len(pipe.dit.blocks), every))
    mods = torch.nn.ModuleList([MemoryRead(dim, heads, slot_feat, tok_feat, md=md, mheads=mheads)
                                for _ in layers]).to(device=pipe.device, dtype=pipe.torch_dtype)
    pipe._mem_mods, pipe._mem_layers = mods, layers
    return mods, layers


def mcsdf_forward(pipe, x, tok_ts, context, vace_context=None, vace_scale=1.0,
                  y=None, clip_feature=None, mem=None, grad_ckpt=False):
    """x [1,16,Tl,h,w], tok_ts [1,L] in [0,1000]. Returns flow velocity [1,16,Tl,h,w].
    mem (I2V): dict with Xtok[1,L,3], slot_P[1,S,3], slot_F[1,S,sf], slot_mask[1,S],
    r_feat[1,L,tf], r_conf[1,L], r_known[1,L] -> geometry-keyed cross-attn read + shortcut."""
    dit = pipe.dit
    B = x.shape[0]
    if y is not None:                                          # I2V: concat image condition
        x = torch.cat([x, y.to(x.dtype)], dim=1)
    xe = dit.patch_embedding(x.to(dit.patch_embedding.weight.dtype))    # [B,dim,f,h,w]
    f, h, w = xe.shape[2], xe.shape[3], xe.shape[4]
    x = xe.flatten(2).transpose(1, 2)                          # [B,L,dim]
    L = f * h * w; dim = dit.dim
    temb = sinusoidal_embedding_1d(dit.freq_dim, tok_ts.reshape(-1)).to(x.dtype)
    t = dit.time_embedding(temb).view(B, L, dim)
    t_mod = dit.time_projection(t).unflatten(2, (6, dim))
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(L, 1, -1).to(x.device)
    context = dit.text_embedding(context.to(x.dtype))
    if clip_feature is not None and getattr(dit, "has_image_input", False):
        context = torch.cat([dit.img_emb(clip_feature.to(x.dtype)), context], dim=1)
    vace_hints = None
    if vace_context is not None and getattr(pipe, "vace", None) is not None:
        vace_hints = pipe.vace(x, vace_context.to(x.dtype), context, t_mod, freqs,
                               use_gradient_checkpointing=grad_ckpt)
    mapping = pipe.vace.vace_layers_mapping if vace_hints is not None else {}
    mem_layers = getattr(pipe, "_mem_layers", []) if mem is not None else []
    midx = 0
    for bid, block in enumerate(dit.blocks):
        if grad_ckpt:
            x = torch.utils.checkpoint.checkpoint(block, x, context, t_mod, freqs, use_reentrant=False)
        else:
            x = block(x, context, t_mod, freqs)
        if vace_hints is not None and bid in mapping:
            x = x + vace_hints[mapping[bid]] * vace_scale
        if bid in mem_layers:                      # geometry-keyed memory read + shortcut
            mod = pipe._mem_mods[midx]
            args = (x, mem["Xtok"], mem["slot_P"], mem["slot_F"], mem["slot_mask"],
                    mem["r_feat"], mem["r_conf"], mem["r_known"])
            x = torch.utils.checkpoint.checkpoint(mod, *args, use_reentrant=False) if grad_ckpt else mod(*args)
            midx += 1
    x = dit.head(x, t)
    x = dit.unpatchify(x, (f, h, w))
    return x


# ---------------------------------------------------------------- LoRA (peft) for 14B
def add_lora(pipe, rank=32, alpha=32, kind="vace13b"):
    """Inject LoRA into the DiT attention/ffn projections; train LoRA (+ vace for VACE) only."""
    from peft import LoraConfig, inject_adapter_in_model
    targets = ["q", "k", "v", "o", "ffn.0", "ffn.2"]
    cfg = LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=targets)
    pipe.dit = inject_adapter_in_model(cfg, pipe.dit)
    train_params = [p for n, p in pipe.dit.named_parameters() if "lora" in n]
    if kind.startswith("vace") and getattr(pipe, "vace", None) is not None:
        for p in pipe.vace.parameters():                       # vace branch is small -> full train
            p.requires_grad_(True); train_params.append(p)
    return train_params
