"""Draw the README images: the cover (one real scan) and the method diagram.

    python assets/make_images.py data/Task04_Hippocampus
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

sys.path.insert(0, str(Path(__file__).parents[1]))
from hippocampus.data import list_cases, load_case
from hippocampus.evaluate import COLORS, draw_slice, draw_surface

HERE = Path(__file__).parent
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def flow(path, steps, note):
    """Draw the method as a row of boxes. `steps` is a list of (title, detail)."""
    fig, ax = plt.subplots(figsize=(12, 2.9))
    n = len(steps)
    for i, (title, detail) in enumerate(steps):
        x = i * 1.0
        ax.add_patch(FancyBboxPatch((x, 0), 0.8, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="#f3f7fd", ec=BLUE, lw=1.4))
        ax.text(x + 0.4, 0.8, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x + 0.4, 0.38, detail, ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.45)
        if i < n - 1:
            ax.annotate("", (x + 0.985, 0.5), (x + 0.815, 0.5), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.4})
    ax.text(0, -0.2, note, fontsize=10, color=MUTED, va="top")
    ax.set_xlim(-0.03, n - 0.17)
    ax.set_ylim(-0.38, 1.05)
    ax.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cover(folder):
    """The first scan in the dataset: raw, outlined by the expert, and in 3D."""
    image, label, _ = load_case(folder, list_cases(folder)[0])
    fig = plt.figure(figsize=(12, 4.6), layout="constrained")
    draw_slice(fig.add_subplot(1, 3, 1), image, label, "MRI slice", outline=False)
    draw_slice(fig.add_subplot(1, 3, 2), image, label, "Expert outline")
    draw_surface(fig.add_subplot(1, 3, 3, projection="3d"), label, "Expert labels in 3D")
    fig.legend(handles=[Patch(color=COLORS[1], label="Anterior (front)"), Patch(color=COLORS[2], label="Posterior (back)")],
               loc="outside lower center", ncols=2, frameon=False, fontsize=11)
    fig.savefig(HERE / "cover.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cover(sys.argv[1] if len(sys.argv) > 1 else "data/Task04_Hippocampus")
    flow(
        HERE / "method.png",
        [
            ("MRI scans", "260 small volumes\naround the\nhippocampus"),
            ("Split", "182 training\n39 validation\n39 test"),
            ("3D U-Net", "1.4 million weights,\nlabels every voxel"),
            ("Measure", "overlap, boundary\nerror and volume"),
            ("Inspect", "worst, typical and\nbest scan in 3D"),
        ],
        "The worst scan is always shown next to the best one.",
    )
