"""Overlap, boundary distance and volume."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice(a, b):
    """Overlap from 0 (none) to 1 (identical). Two empty masks count as identical."""
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * (a & b).sum() / total)


def hd95(a, b, spacing=(1.0, 1.0, 1.0)):
    """95th percentile of the distances between the two surfaces, in millimetres."""
    if not a.any() or not b.any():
        return 0.0 if not a.any() and not b.any() else float("nan")
    edge_a, edge_b = a & ~binary_erosion(a), b & ~binary_erosion(b)
    to_b = distance_transform_edt(~edge_b, sampling=spacing)[edge_a]
    to_a = distance_transform_edt(~edge_a, sampling=spacing)[edge_b]
    return float(np.percentile(np.concatenate([to_a, to_b]), 95))


def volume_mm3(mask, voxel_volume=1.0):
    return float(mask.sum() * voxel_volume)
