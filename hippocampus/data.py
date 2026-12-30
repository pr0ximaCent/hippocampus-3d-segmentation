"""Download the scans, split them, and bring them to one size.

    python -m hippocampus.data
"""

import argparse
import tarfile
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar"
LABELS = ("Background", "Anterior", "Posterior")
SHAPE = (48, 64, 48)  # large enough for every scan, and divisible by 8 for the network


def download(root="data"):
    """Fetch and unpack the 28 MB archive. Does nothing if it is already there."""
    root = Path(root)
    folder = root / "Task04_Hippocampus"
    if (folder / "dataset.json").exists():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "Task04_Hippocampus.tar"
    urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    archive.unlink()
    return folder


def list_cases(folder):
    """Return the sorted names of all labelled scans (skipping macOS '._' files)."""
    return sorted(p.name for p in (Path(folder) / "labelsTr").glob("hippocampus_*.nii.gz"))


def person(name):
    """The scans come in pairs: 001 and 002 are the two sides of one brain, 003 and 004 of the next, and so on.

    The dataset does not say this. It was found by comparing brightness: these pairs are almost identical in it.
    """
    return (int(name.split("_")[1][:3]) + 1) // 2


def split_cases(cases, seed=0):
    """70% training, 15% validation, 15% test, counted in people. Both sides of a brain always stay together."""
    people = np.random.default_rng(seed).permutation(sorted({person(c) for c in cases})).tolist()
    n = max(1, round(0.15 * len(people)))
    groups = {"train": people[2 * n :], "val": people[:n], "test": people[n : 2 * n]}
    return {k: [c for c in sorted(cases) if person(c) in set(g)] for k, g in groups.items()}


def load_case(folder, name):
    """Return (image, label, volume of one voxel in cubic millimetres)."""
    image = nib.load(Path(folder) / "imagesTr" / name)
    label = nib.load(Path(folder) / "labelsTr" / name)
    voxel = float(np.prod(image.header.get_zooms()[:3]))
    x = image.get_fdata(dtype=np.float32)
    x = (x - x.mean()) / (x.std() + 1e-6)
    return x, np.asarray(label.dataobj).astype(np.int64), voxel


def pad(volume, shape=SHAPE):
    """Centre the volume in a larger box of zeros."""
    if any(s > t for s, t in zip(volume.shape, shape)):
        raise ValueError(f"scan of size {volume.shape} does not fit in {shape}; increase SHAPE")
    before = [(t - s) // 2 for s, t in zip(volume.shape, shape)]
    return np.pad(volume, [(b, t - s - b) for b, s, t in zip(before, volume.shape, shape)])


def load_split(folder, names):
    """Return stacked images [n, 1, ...], labels [n, ...] and voxel volumes."""
    images, labels, voxels = zip(*(load_case(folder, n) for n in names))
    x = torch.from_numpy(np.stack([pad(i) for i in images]))[:, None]
    return x, torch.from_numpy(np.stack([pad(i) for i in labels])), np.array(voxels)


def fake_cases(n=8, seed=0):
    """Bright two-part ellipsoids in noise. Used by the tests, never for results."""
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*(np.arange(s) for s in SHAPE), indexing="ij"))
    images, labels = [], []
    for _ in range(n):
        centre = np.array(SHAPE) / 2 + rng.uniform(-4, 4, 3)
        radius = np.array([8, 16, 8]) + rng.uniform(-2, 2, 3)
        inside = (((grid - centre[:, None, None, None]) / radius[:, None, None, None]) ** 2).sum(0) < 1
        label = np.where(inside, np.where(grid[1] > centre[1], 1, 2), 0)
        images.append(label * 1.5 + rng.normal(0, 0.3, SHAPE))
        labels.append(label)
    x = torch.from_numpy(np.stack(images).astype(np.float32))[:, None]
    return x, torch.from_numpy(np.stack(labels).astype(np.int64)), np.ones(n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    folder = download(p.parse_args().data)
    print({k: len(v) for k, v in split_cases(list_cases(folder)).items()})
