"""Train the network, keep the best validation epoch, and predict the test scans.

    python -m hippocampus.train              # full training
    python -m hippocampus.train --quick      # 8 scans, 1 epoch, to check the setup
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .data import download, list_cases, load_split, split_cases
from .metrics import dice
from .model import UNet3D, dice_ce_loss


@torch.no_grad()
def predict(net, x, batch_size=4):
    net.eval()
    device = next(net.parameters()).device
    return torch.cat([net(b.to(device)).argmax(1).cpu() for b in x.split(batch_size)])


def mean_dice(guess, truth):
    """Average over scans and over the two hippocampus parts."""
    g, t = guess.numpy(), truth.numpy()
    return float(np.mean([dice(a == k, b == k) for a, b in zip(g, t) for k in (1, 2)]))


def augment(x, y, gen):
    """Small random shifts and brightness changes. No flips: left and right differ."""
    shift = torch.randint(-3, 4, (3,), generator=gen).tolist()
    x, y = x.roll(shift, (2, 3, 4)), y.roll(shift, (1, 2, 3))
    scale = 1 + 0.2 * (torch.rand(len(x), 1, 1, 1, 1, generator=gen) - 0.5)
    offset = 0.2 * (torch.rand(len(x), 1, 1, 1, 1, generator=gen) - 0.5)
    return x * scale + offset, y


def fit(train, val, epochs=60, lr=1e-3, batch_size=4, width=16, seed=0, log=print):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = UNet3D(width=width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for idx in torch.randperm(len(train[0]), generator=gen).split(batch_size):
            x, y = augment(train[0][idx], train[1][idx], gen)
            opt.zero_grad()
            loss = dice_ce_loss(net(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        score = mean_dice(predict(net, val[0]), val[1])
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_dice": score})
        log(f"epoch {epoch:3d}  loss {np.mean(losses):.3f}  validation Dice {score:.3f}")
        if score > best:
            best, best_state = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return net, history


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=4, help="lower this if the GPU runs out of memory")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    folder = download(args.data)
    cases = list_cases(folder)
    if args.quick:
        cases, args.epochs = cases[:8], 1
    split = split_cases(cases)
    train, val, test = (load_split(folder, split[k]) for k in ("train", "val", "test"))
    net, history = fit(train, val, args.epochs, batch_size=args.batch_size, width=args.width)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "model.pt")
    np.savez_compressed(
        out / "predictions.npz",
        names=np.array(split["test"]),
        image=test[0][:, 0].numpy(),
        truth=test[1].numpy().astype(np.uint8),
        guess=predict(net, test[0]).numpy().astype(np.uint8),
        voxel=test[2],
    )
    (out / "history.json").write_text(json.dumps({"split": split, "epochs": history}, indent=2))
    print(f"saved model and test predictions in {out}")


if __name__ == "__main__":
    main()
