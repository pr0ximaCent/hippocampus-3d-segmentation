"""Score the test predictions and draw the README figures.

    python -m hippocampus.evaluate
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.measure import marching_cubes

from .data import LABELS
from .metrics import dice, hd95, volume_mm3

COLORS = {1: "#257de0", 2: "#f47230"}


def score_all(saved):
    """One row per test scan. Voxels are treated as cubes when measuring distance."""
    rows = []
    for name, truth, guess, voxel in zip(saved["names"], saved["truth"], saved["guess"], saved["voxel"]):
        row = {"scan": str(name).replace(".nii.gz", "")}
        for k in (1, 2):
            part = LABELS[k].lower()
            row[f"dice_{part}"] = dice(truth == k, guess == k)
            row[f"hd95_{part}"] = hd95(truth == k, guess == k, (voxel ** (1 / 3),) * 3)
        row["volume_expert"] = volume_mm3(truth > 0, voxel)
        row["volume_model"] = volume_mm3(guess > 0, voxel)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["dice_mean"] = df[["dice_anterior", "dice_posterior"]].mean(axis=1)
    return df.sort_values("dice_mean").reset_index(drop=True)


def draw_surface(ax, label, title):
    """Draw both parts of a label volume as 3D surfaces."""
    where = np.argwhere(label > 0)
    for k, color in COLORS.items():
        if (label == k).any():
            verts, faces, *_ = marching_cubes(np.pad(label == k, 1).astype(float), 0.5)
            ax.plot_trisurf(*(verts - 1).T[:2], faces, (verts - 1)[:, 2], color=color, linewidth=0, antialiased=False)
    if len(where):
        low, high = where.min(0), where.max(0) + 1
        ax.set_xlim(low[0], high[0]), ax.set_ylim(low[1], high[1]), ax.set_zlim(low[2], high[2])
        ax.set_box_aspect(high - low)
    ax.set_axis_off()
    ax.view_init(25, -20)
    ax.set_title(title, fontsize=11)


def draw_slice(ax, image, label, title, outline=True, k=None):
    """Show slice k, or the slice with the most hippocampus, with or without the outline."""
    k = int((label > 0).sum(axis=(0, 1)).argmax()) if k is None else k
    ax.imshow(image[:, :, k].T, cmap="gray", origin="lower")
    for part, color in COLORS.items():
        if outline and (label[:, :, k] == part).any():
            ax.contour((label[:, :, k] == part).T.astype(float), [0.5], colors=[color], linewidths=1.8)
    ax.set_axis_off()
    ax.set_title(title, fontsize=11)


def make_all(results="results"):
    results = Path(results)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    saved = dict(np.load(results / "predictions.npz"))
    df = score_all(saved)
    df.to_csv(results / "scans.csv", index=False)
    position = {str(n).replace(".nii.gz", ""): i for i, n in enumerate(saved["names"])}

    picks = {"Worst scan": 0, "Typical scan": len(df) // 2, "Best scan": len(df) - 1}
    fig = plt.figure(figsize=(11, 9), layout="constrained")
    for r, (title, row) in enumerate(picks.items()):
        i = position[df["scan"][row]]
        k = int((saved["truth"][i] > 0).sum(axis=(0, 1)).argmax())  # the same slice for expert and model
        for c, kind in enumerate(("truth", "guess")):
            who = "expert" if kind == "truth" else f"model, Dice {df['dice_mean'][row]:.2f}"
            draw_slice(fig.add_subplot(3, 4, 4 * r + c + 1), saved["image"][i], saved[kind][i], f"{title}: {who}", k=k)
            draw_surface(fig.add_subplot(3, 4, 4 * r + c + 3, projection="3d"), saved[kind][i], who)
    fig.savefig(figures / "cases.png", dpi=140)
    plt.close(fig)

    mean = (df["volume_expert"] + df["volume_model"]) / 2
    gap = df["volume_model"] - df["volume_expert"]
    bias, spread = gap.mean(), 1.96 * gap.std(ddof=1) if len(gap) > 1 else 0.0
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    ax.scatter(mean, gap, s=45, color="#257de0", edgecolor="white", linewidth=1)
    lines = [(bias, "average")] + ([(bias - spread, "95% range"), (bias + spread, "95% range")] if spread else [])
    for y, text in lines:
        ax.axhline(y, color="#8a8a8a", linewidth=1)
        ax.annotate(f"{text} {y:+.0f}", (1, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", color="#666666", fontsize=9)
    ax.set_xlabel("Hippocampus volume, average of expert and model (mm³)")
    ax.set_ylabel("Model minus expert (mm³)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "volume.png", dpi=160)
    plt.close(fig)

    lines = ["| Part | Dice (mean) | Dice (worst scan) | Boundary error, HD95 (median) |", "|---|---|---|---|"]
    for part in ("anterior", "posterior"):
        d, h = df[f"dice_{part}"], df[f"hd95_{part}"]
        lines.append(f"| {part.title()} | {d.mean():.3f} | {d.min():.3f} | {h.median():.2f} mm |")
    lines += ["", f"Volume error: {bias:+.0f} mm³ on average, 95% range {bias - spread:+.0f} to {bias + spread:+.0f} mm³."]
    missed = int(df[["hd95_anterior", "hd95_posterior"]].isna().any(axis=1).sum())
    if missed:
        lines += ["", f"{missed} scan(s) had a part the model missed completely; HD95 is undefined there and left out."]
    (results / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return figures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    print(f"saved figures in {make_all(p.parse_args().results)}")
