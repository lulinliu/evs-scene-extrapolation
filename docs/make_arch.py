"""Render the MCSDF architecture diagram to a presentation PNG (matplotlib/Agg, no cairo)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 172, 100
fig, ax = plt.subplots(figsize=(17.2, 10.0), dpi=150)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

C = dict(gen="#f1f5f9", geo="#eef2ff", mem="#fef3c7", read="#ecfeff",
         dit="#f8fafc", nov="#dcfce7", flow="#eef2ff", wb="#fef2f2")
S = dict(gen="#94a3b8", geo="#6366f1", mem="#f59e0b", read="#06b6d4",
         dit="#334155", nov="#16a34a", wb="#dc2626")

def box(x, y, w, h, fc, ec, lw=2, r=0.03):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r*100}",
                                fc=fc, ec=ec, lw=lw, mutation_aspect=0.5))
def txt(x, y, s, sz=11, w="normal", c="#0f172a", ha="center"):
    ax.text(x, y, s, fontsize=sz, fontweight=w, color=c, ha=ha, va="center")
def arrow(x1, y1, x2, y2, c="#334155", ls="-", lw=2.4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18,
                                 color=c, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))

# title
txt(4, 96, "MCSDF — Memory-Conditioned Scene Diffusion Forcing", 22, "bold", ha="left")
txt(4, 91.5, "Posed scene extrapolation on Wan2.1-I2V-14B: reuse what the world memory knows, generate the unknown once, keep it consistent on revisit.",
    12.5, c="#475569", ha="left")

# inputs
box(5, 68, 21, 15, C["gen"], S["gen"]); txt(15.5, 79.5, "Inputs", 13, "bold")
txt(15.5, 75, "sparse observed frames", 10, c="#475569")
txt(15.5, 71.5, "target camera trajectory", 10, c="#475569")
# geometry
box(30, 68, 23, 15, C["geo"], S["geo"]); txt(41.5, 79.5, "Geometry lift", 13, "bold")
txt(41.5, 75.5, "feed-forward metric depth", 10, c="#475569")
txt(41.5, 72.5, "back-project → 3D points", 10, c="#475569")
txt(41.5, 69.6, "depth = memory index, not pixels", 9, c="#64748b")
# world memory
box(57, 50, 27, 33, C["mem"], S["mem"], lw=3); txt(70.5, 79.5, "Persistent World Memory", 13.5, "bold")
txt(70.5, 76, "voxel-hashed 3D points (world frame)", 9, c="#64748b")
for i, s in enumerate(["• 3D position   • appearance / feature", "• observation count  n",
                       "• viewing directions", "• observed vs hypothesis"]):
    txt(70.5, 72.5 - i*2.7, s, 9.5, c="#475569")
txt(70.5, 60, "accumulates across the trajectory", 10, "bold")
txt(70.5, 57, "additive · order-independent · no forgetting", 8.5, c="#64748b")
box(59, 51.5, 23, 4.2, "#fffbeb", S["mem"], lw=1.2); txt(70.5, 53.6, "the state that replaces a 3DGS fit", 8.5, "bold")
# reader
box(88, 50, 26, 33, C["read"], S["read"]); txt(101, 79.5, "Reader (per target view)", 12.5, "bold")
txt(101, 76, "z-buffer render memory → camera", 8.5, c="#64748b")
box(90, 68.5, 22, 5.5, "#fff", S["read"], lw=1.2); txt(101, 71.9, "knownness field  k ∈ [0,1]", 10, "bold"); txt(101, 69.4, "coverage × count × view-diversity", 8, c="#64748b")
box(90, 61.5, 22, 5.5, "#fff", S["read"], lw=1.2); txt(101, 65, "z_mem: reprojected memory latent", 9.5, "bold"); txt(101, 62.6, "per-token content to reuse", 8, c="#64748b")
box(90, 54.5, 22, 5.5, "#fff", S["read"], lw=1.2); txt(101, 58, "per-token 3D world position  X", 9.5, "bold"); txt(101, 55.6, "key for geometry-keyed attention", 8, c="#64748b")
# DiT
box(118, 30, 34, 53, C["dit"], S["dit"], lw=3); txt(135, 79.5, "Wan2.1-I2V-14B DiT", 13.5, "bold")
txt(135, 76, "frozen backbone + LoRA · 4 conditioning channels", 8.5, c="#64748b")
def chan(y, title, sub, novel):
    box(120, y, 30, 6.6, C["nov"] if novel else C["gen"], S["nov"] if novel else S["gen"], lw=2.4 if novel else 1.5)
    txt(135, y+4.4, title, 9.8, "bold"); txt(135, y+1.7, sub, 7.8, c="#475569")
chan(67, "① concat + self-attn  (I2V native)", "reference-image latent y + CLIP", False)
chan(58.5, "② 3D-RoPE cross-attention", "Q@X ← memory slots K,V@P  (geometry-keyed)", True)
chan(50, "③ confidence-gated ResNet shortcut", "exact 3D match → copy content through (hard)", True)
chan(41.5, "④ per-token Diffusion Forcing", "knownness k → per-token noise: known low / unknown high", True)
box(120, 32, 30, 7.5, C["geo"], S["geo"], lw=1.5); txt(135, 37, "flow-match denoise → x0 → VAE decode", 9, "bold"); txt(135, 34, "per-token timestep on the DiT token grid", 7.8, c="#64748b")
# output
box(156, 55, 12, 14, C["gen"], S["gen"]); txt(162, 63.5, "Generated", 11, "bold"); txt(162, 60, "video", 11, "bold")

# forward arrows
arrow(26, 75.5, 30, 75.5); arrow(53, 75.5, 57, 75.5); arrow(84, 66, 88, 66)
arrow(114, 62, 118, 62); arrow(152, 62, 156, 62)
# write-back loop (red dashed)
wb = FancyArrowPatch((162, 55), (70.5, 50), connectionstyle="arc3,rad=0", arrowstyle="-|>",
                     mutation_scale=18, color=S["wb"], lw=2.4, linestyle=(0, (6, 4)))
ax.add_patch(FancyArrowPatch((162, 55), (162, 24), arrowstyle="-", color=S["wb"], lw=2.4, linestyle=(0, (6, 4))))
ax.add_patch(FancyArrowPatch((162, 24), (70.5, 24), arrowstyle="-", color=S["wb"], lw=2.4, linestyle=(0, (6, 4))))
ax.add_patch(FancyArrowPatch((70.5, 24), (70.5, 49.5), arrowstyle="-|>", mutation_scale=18, color=S["wb"], lw=2.4, linestyle=(0, (6, 4))))
box(44, 19.5, 82, 6, C["wb"], S["wb"], lw=1.5)
txt(85, 23.4, "Write-back: generated unknown → back-project → hypothesis points", 10, "bold", c="#b91c1c")
txt(85, 20.6, "“sample the unknown once” → persistent world state → consistent on any revisit", 8.5, c="#b91c1c")

# legend
box(5, 4, 162, 11, "#fafafa", "#e2e8f0", lw=1.2)
ax.add_patch(FancyBboxPatch((8, 10.5), 2, 2, boxstyle="round,pad=0.02", fc=C["nov"], ec=S["nov"], lw=2))
txt(11.5, 11.5, "green = novel modules ②③④  (geometry-keyed memory read · hard-preservation shortcut · knownness-driven per-token noise)", 9.5, c="#475569", ha="left")
ax.add_patch(FancyBboxPatch((8, 6.5), 2, 2, boxstyle="round,pad=0.02", fc=C["mem"], ec=S["mem"], lw=2))
txt(11.5, 7.5, "amber = persistent 3D world memory (state carried across the trajectory)", 9.5, c="#475569", ha="left")
txt(96, 11.5, "Key idea: the per-token noise “map” is the 3D memory rendered into the current camera —", 9.5, "bold", c="#0f172a", ha="left")
txt(96, 8, "so knownness survives camera motion and revisits read back the same world.", 9.5, c="#475569", ha="left")

plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
plt.savefig("/DATA/lulin/evs/docs/architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
print("WROTE docs/architecture.png")
