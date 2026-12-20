"""Train tiny single-scale center detector from CC BY prawn cutouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import TRAIN, VALID, example, load, patches


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 1
        for n, s in [
            (8, 2),
            (16, 2),
            (24, 1),
            (24, 1),
            (24, 1),
            (24, 1),
            (24, 1),
            (24, 1),
            (24, 1),
        ]:
            layers.extend(
                [nn.Conv2d(c, n, 3, s, 1, bias=False), nn.BatchNorm2d(n), nn.ReLU()]
            )
            c = n
        self.layers = nn.Sequential(*layers, nn.Conv2d(c, 5, 1))
        self.layers[-1].bias.data[4] = -4

    def forward(self, x):
        x = (x - 0.5) * 5
        return self.layers(x - F.avg_pool2d(x, 9, 1, 4, count_include_pad=False))


class Export(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        y, x = torch.meshgrid(torch.arange(40), torch.arange(40), indexing="ij")
        self.register_buffer("grid", torch.stack([x, y])[None] + 0.5)

    def forward(self, image):
        z = self.net(F.avg_pool2d(image.mean(1, keepdim=True), 4))
        p = z[:, 4:].sigmoid()
        p = p * (p == F.max_pool2d(p, 3, 1, 1))
        return torch.cat(
            [(z[:, :2] + self.grid) * 16, z[:, 2:4].clamp(-3, 2).exp() * 96, p], 1
        ).flatten(2)


def step(net, cuts, rng, device):
    x, y = zip(*(example(cuts, rng) for _ in range(12)))
    t = torch.from_numpy(np.stack(y)).to(device)
    z = net(torch.from_numpy(np.stack(x)[:, None]).to(device))
    mask = t[:, 4:]
    p = z[:, 4:].sigmoid()
    focal = (
        F.binary_cross_entropy_with_logits(z[:, 4:], mask, reduction="none")
        * (p - mask).square()
    )
    return (
        focal.sum() + ((z[:, :4] - t[:, :4]).abs() * mask).sum()
    ) / mask.sum().clamp(min=1)


def export(net, out):
    torch.onnx.export(
        Export(net.cpu().eval()).eval(),
        torch.zeros(1, 3, 640, 640),
        str(out / "model.onnx"),
        opset_version=17,
        dynamo=False,
        input_names=["images"],
        output_names=["boxes"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("output", type=Path)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(41)
    cv_seed = 41
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = patches(load(a.root, "DB2", TRAIN))
    val = patches(load(a.root, "DB3", VALID))
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    if a.resume:
        state = torch.load(out / "last.pt", map_location=device, weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        best = min(v[1] for v in history)
    for epoch in range(len(history), a.epochs):
        if epoch in (10, 20):
            opt.param_groups[0]["lr"] *= 0.4
        net.train()
        rng = np.random.RandomState(cv_seed + epoch)
        losses = []
        for _ in range(70):
            opt.zero_grad()
            loss = step(net, train, rng, device)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            rng = np.random.RandomState(101)
            score = float(
                np.mean([step(net, val, rng, device).item() for _ in range(8)])
            )
        history.append([float(np.mean(losses)), score])
        print(epoch, history[-1], flush=True)
        (out / "loss.json").write_text(json.dumps(history))
        torch.save(
            {
                "net": net.state_dict(),
                "optimizer": opt.state_dict(),
                "history": history,
            },
            out / "last.pt",
        )
        if score < best:
            best = score
            torch.save(net.state_dict(), out / "best.pt")
        if epoch - np.argmin([v[1] for v in history]) >= 6:
            break
    net.load_state_dict(
        torch.load(out / "best.pt", weights_only=True, map_location=device)
    )
    export(net, out)


if __name__ == "__main__":
    main()
