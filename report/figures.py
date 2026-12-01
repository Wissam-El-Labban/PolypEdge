"""Report figures, drawn from results/full_eval.csv (934 images not used in earlier experiments)."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
rows = {r["config"]: r for r in csv.DictReader(open(HERE.parent / "results" / "full_eval.csv")) if r["subset"] == "new"}
val = lambda c, k: float(rows[c][f"{k}_dice"])
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})
TEAL, ORANGE, GREY = "#1B7F8C", "#E4572E", "#666666"

# Figure 1, pipeline
fig, ax = plt.subplots(figsize=(6.5, 1.9))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3)
ax.axis("off")


def box(x, y, w, text, fill="#E4E9EB", color="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec="none"))
    ax.text(x + w / 2, y + 0.45, text, ha="center", va="center", color=color, fontsize=9.5)


def arrow(a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=GREY))


box(0.1, 1.8, 1.3, "Image")
box(1.9, 1.8, 3.1, "EfficientViT image encoder\ncompressed here", TEAL, "white")
box(5.5, 1.8, 2.2, "Mask decoder", ORANGE, "white")
box(8.4, 1.8, 1.5, "Polyp mask")
box(1.9, 0.2, 3.1, "Prompt encoder")
box(0.1, 0.2, 1.3, "Click or box")
arrow((1.4, 2.25), (1.9, 2.25))
arrow((5.0, 2.25), (5.5, 2.25))
arrow((7.7, 2.25), (8.4, 2.25))
arrow((1.4, 0.65), (1.9, 0.65))
ax.plot([5.0, 6.6], [0.65, 0.65], color=GREY, lw=1)
arrow((6.6, 0.65), (6.6, 1.8))
fig.savefig(HERE / "fig1.png", dpi=220, bbox_inches="tight")

# Figure 2, size against Dice
sizes = [25, 30, 35, 45, 60]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
for ax, k, title, base, label in ((axes[0], "box", "Box prompts", "ellipse fill", "Ellipse, no model"),
                                  (axes[1], "point", "Click prompts", "disc at click", "Circle, no model")):
    ax.plot(sizes, [val(f"Mixed {s}MB group", k) for s in sizes], "o-", color=TEAL, label="Mixed precision")
    ax.axhline(val("FP32", k), color="black", ls="--", lw=1, label="Full size, 139 MB")
    ax.axhline(val(base, k), color=ORANGE, ls=":", lw=1.8, label=label)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Model size in MB")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(sizes)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
axes[0].set_ylabel("Mean Dice")
fig.tight_layout()
fig.savefig(HERE / "fig2.png", dpi=220)

# Figure 3, activation-aware scaling against plain group rounding
sizes = [25, 35, 45, 60]
fig, ax = plt.subplots(figsize=(6.5, 2.4))
for off, arm, color, label in ((-0.19, "group", TEAL, "Plain group rounding"), (0.19, "awq", ORANGE, "With activation-aware scaling")):
    v = [val(f"Mixed {s}MB {arm}", "point") for s in sizes]
    bars = ax.bar([i + off for i in range(len(sizes))], v, 0.36, color=color, label=label)
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
ax.set_xticks(range(len(sizes)), [f"{s} MB" for s in sizes])
ax.set_ylabel("Mean click Dice")
ax.set_ylim(0, 0.82)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(HERE / "fig3.png", dpi=220)
print("ok")
