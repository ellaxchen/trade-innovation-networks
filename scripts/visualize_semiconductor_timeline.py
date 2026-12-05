"""
Illustrative timeline of where semiconductor stages were concentrated.

Rows: design, fabrication, packaging, testing.
Columns: 1970s-2010s.
Each cell names the leading location(s); the coloured stripe marks the
first-listed location. Sources: Langlois & Steinmueller (1999); Brown &
Linden (2009).

Output: ../plots/semiconductor_stage_timeline.png

Usage: python visualize_semiconductor_timeline.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
CELL = "#f7f7f5"

COLORS = {
    "US": "#2a78d6",
    "Japan": "#eb6834",
    "Korea": "#1baf7a",
    "Taiwan": "#4a3aa7",
    "China": "#eda100",
    "Southeast Asia": "#008300",
}

DECADES = ["1970s", "1980s", "1990s", "2000s", "2010s"]
STAGES = [
    ("Design",
     ["US", "US", "US", "US", "US"]),
    ("Fabrication",
     ["US", "US, Japan", "Japan",
      "Japan\nKorea, Taiwan", "Korea, Taiwan\nChina"]),
    ("Packaging",
     ["US", "Singapore\nMalaysia", "Malaysia\nPhilippines",
      "China\nMalaysia", "China"]),
    ("Testing",
     ["US", "Singapore\nMalaysia", "Malaysia, Philippines\nTaiwan",
      "China, Taiwan", "China, Taiwan"]),
]


def leading_color(text):
    first = text.replace("\n", ",").split(",")[0].strip()
    if first in COLORS:
        return COLORS[first]
    if first in {"Singapore", "Malaysia", "Philippines"}:
        return COLORS["Southeast Asia"]
    return "#898781"


fig, ax = plt.subplots(figsize=(11.6, 5.9), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
ax.set_xlim(-1.55, 5.05)
ax.set_ylim(-0.95, 4.55)
ax.axis("off")

n_rows = len(STAGES)
for i, (stage, cells) in enumerate(STAGES):
    y = n_rows - 1 - i
    ax.text(-0.10, y + 0.5, stage, ha="right", va="center",
            fontsize=11.5, fontweight="bold", color=INK)
    for j, text in enumerate(cells):
        x = j
        box = FancyBboxPatch(
            (x + 0.03, y + 0.06), 0.94, 0.88,
            boxstyle="round,pad=0.005,rounding_size=0.04",
            linewidth=0.8, edgecolor=GRID, facecolor=CELL, zorder=1)
        ax.add_patch(box)
        ax.add_patch(FancyBboxPatch(
            (x + 0.06, y + 0.10), 0.050, 0.80,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            linewidth=0, facecolor=leading_color(text), zorder=2))
        ax.text(x + 0.55, y + 0.50, text, ha="center", va="center",
                fontsize=9.6, color=INK, zorder=3, linespacing=1.25)

for j, decade in enumerate(DECADES):
    ax.text(j + 0.50, 4.20, decade, ha="center", va="center",
            fontsize=10.8, fontweight="bold", color=INK2)

# legend
legend_y = -0.40
x = 0.0
for name, color in COLORS.items():
    label = "United States" if name == "US" else name
    ax.add_patch(plt.Rectangle((x, legend_y), 0.050, 0.10,
                               facecolor=color, linewidth=0, clip_on=False))
    ax.text(x + 0.070, legend_y + 0.050, label, va="center", ha="left",
            fontsize=8.6, color=INK2)
    x += 0.070 + len(label) * 0.055 + 0.20

ax.text(0.0, legend_y - 0.28,
        "Stripe = first-listed location. Illustrative, not exhaustive; "
        "sources: Langlois & Steinmueller (1999); Brown & Linden (2009).",
        fontsize=8.0, color=INK2)

fig.suptitle("Where semiconductor stages were concentrated, 1970s–2010s",
             fontsize=12.8, fontweight="bold", color=INK, x=0.02, ha="left",
             y=0.99)
fig.tight_layout(rect=[0, 0.02, 1, 0.94])
fig.savefig("../plots/semiconductor_stage_timeline.png", dpi=220,
            facecolor=SURFACE, bbox_inches="tight")
print("Saved -> ../plots/semiconductor_stage_timeline.png")
