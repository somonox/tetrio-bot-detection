"""다음 수의 높이와 빈칸·굴곡 변화, 줄 삭제 여부를 미래 정보 없이 예측한다."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from network import PlayEncoder

torch.set_num_threads(4)
device = os.getenv("PLAY_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
root = Path("data/pretrain")
out = Path("results/pretrain")


class Forecast(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = PlayEncoder(width)
        self.predict = nn.Linear(64, 14)

    def forward(self, x):
        z = self.net.embed(x) + self.net.pos[:, : x.size(1)]
        for block in self.net.layers[:2]:
            z = block(z, causal=True)
        return self.predict(self.net.layers[2](z))


def target(a):
    return np.diff(a[:, :, :13], axis=1), (a[:, 1:, 28] > 0).astype("float32")


def scale(x):
    mean = x.mean((0, 1), dtype=np.float64).astype("float32")
    sd = x.std((0, 1), dtype=np.float64).astype("float32")
    sd[sd < 1e-5] = 1
    return mean, sd


def run(width):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    train = np.load(root / "train.npy")[:, :, :width]
    val = np.load(root / "valid.npy")[:, :, :width]
    mu, sd = scale(train[:, :-1])
    y, clear = target(train)
    base, unit = scale(y)

    def array(a):
        return torch.tensor(a, dtype=torch.float32, device=device)

    def x(a):
        return array(((a[:, :-1] - mu) / sd).clip(-6, 6))

    tx = x(train)
    ty = array((y - base) / unit)
    tc = array(clear)
    vx = x(val)
    vy, vc = target(val)
    model = Forecast(width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

    def stats(pred, cp):
        mse = ((pred - vy) ** 2).mean((0, 1))
        return dict(
            columns_rmse=np.sqrt(mse[:10].mean()),
            peak_rmse=np.sqrt(mse[10]),
            holes_rmse=np.sqrt(mse[11]),
            roughness_rmse=np.sqrt(mse[12]),
            clear_brier=np.mean((cp - vc) ** 2),
        )

    log = [dict(width=width, epoch=0, **stats(base, clear.mean()))]
    for epoch in range(1, 9):
        model.train()
        for ids in torch.tensor(rng.permutation(len(train)), device=device, dtype=torch.long).split(192):
            opt.zero_grad(set_to_none=True)
            pred = model(tx[ids])
            loss = F.mse_loss(pred[:, :, :13], ty[ids]) + 0.5 * F.binary_cross_entropy_with_logits(
                pred[:, :, 13], tc[ids]
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(b) for b in vx.split(192)])
            log.append(
                dict(
                    width=width,
                    epoch=epoch,
                    **stats(
                        pred[:, :, :13].cpu().numpy() * unit + base,
                        pred[:, :, 13].sigmoid().cpu().numpy(),
                    ),
                )
            )
        print(
            width, epoch, round(log[-1]["columns_rmse"], 4), round(log[-1]["clear_brier"], 4), flush=True
        )
    # 20번째 이후의 입력을 전부 바꿔도 앞의 예측은 같아야 한다.
    with torch.no_grad():
        a = vx[:8].clone()
        before = model(a)
        a[:, 20:] = a[:, 20:].flip(1) * (-1)
        torch.testing.assert_close(before[:, :20], model(a)[:, :20], atol=2e-5, rtol=2e-5)
    torch.save(
        dict(
            weights=model.cpu().state_dict(),
            mean=torch.tensor(mu),
            std=torch.tensor(sd),
            base=torch.tensor(base),
            unit=torch.tensor(unit),
            width=width,
            epochs=8,
            seed=42,
        ),
        root / f"forecast{width}.pt",
    )
    pd.DataFrame(log).to_csv(out / f"forecast{width}.csv", index=False)
