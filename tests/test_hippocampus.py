import numpy as np
import pytest
import torch

from hippocampus import evaluate
from hippocampus.data import SHAPE, fake_cases, pad, person, split_cases
from hippocampus.metrics import dice, hd95, volume_mm3
from hippocampus.model import UNet3D, dice_ce_loss
from hippocampus.train import augment, fit, mean_dice, predict


def cube(start, size=6):
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[tuple(slice(s, s + size) for s in start)] = True
    return mask


def test_dice_on_known_shapes():
    assert dice(cube((2, 2, 2)), cube((2, 2, 2))) == 1
    assert dice(cube((2, 2, 2)), cube((12, 12, 12))) == 0
    assert dice(cube((2, 2, 2)), cube((5, 2, 2))) == pytest.approx(0.5)


def test_boundary_distance_and_volume():
    a = cube((2, 2, 2))
    assert hd95(a, a) == 0
    assert hd95(a, cube((5, 2, 2))) == pytest.approx(3)
    assert np.isnan(hd95(a, np.zeros_like(a)))
    assert volume_mm3(a, 2.0) == 432


def test_split_keeps_both_sides_of_a_brain_together_and_is_repeatable():
    cases = [f"hippocampus_{i:03d}.nii.gz" for i in range(1, 261)]
    split = split_cases(cases)
    assert [len(split[k]) for k in ("train", "val", "test")] == [180, 40, 40]
    assert sorted(sum(split.values(), [])) == cases
    assert person(cases[0]) == person(cases[1]) != person(cases[2])
    people = [{person(c) for c in names} for names in split.values()]
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])
    assert split == split_cases(cases[::-1])


def test_pad_keeps_every_voxel_and_rejects_large_scans():
    v = np.random.default_rng(0).random((35, 51, 37))
    assert pad(v).shape == SHAPE and pad(v).sum() == pytest.approx(v.sum())
    with pytest.raises(ValueError, match="does not fit"):
        pad(np.zeros((80, 10, 10)))


def test_augmentation_moves_image_and_label_together():
    y = torch.zeros(1, *SHAPE, dtype=torch.long)
    y[0, 20:25, 30:35, 20:25] = 1
    x, y2 = augment(y[:, None].float() * 10, y, torch.Generator().manual_seed(1))
    assert torch.equal(x[:, 0] > 5, y2 == 1)


def test_network_output_shape_and_perfect_loss():
    assert UNet3D(width=4)(torch.zeros(1, 1, *SHAPE)).shape == (1, 3, *SHAPE)
    _, y, _ = fake_cases(1)
    perfect = 50 * torch.nn.functional.one_hot(y, 3).movedim(-1, 1).float()
    assert dice_ce_loss(perfect, y).item() < 0.01


def test_training_improves_and_every_output_is_written(tmp_path):
    x, y, voxel = fake_cases(8)
    net, history = fit((x[:5], y[:5]), (x[5:], y[5:]), epochs=6, lr=5e-3, batch_size=1, width=4, log=lambda *_: None)
    guess = predict(net, x[5:])
    assert mean_dice(guess, y[5:]) > 0.5
    np.savez(tmp_path / "predictions.npz", names=np.array(["a.nii.gz", "b.nii.gz", "c.nii.gz"]), image=x[5:, 0].numpy(),
             truth=y[5:].numpy(), guess=guess.numpy(), voxel=voxel[5:])
    figures = evaluate.make_all(tmp_path)
    assert (figures / "cases.png").exists() and (figures / "volume.png").exists()
    assert "Anterior" in (tmp_path / "table.md").read_text(encoding="utf-8")
