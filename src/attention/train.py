"""분리한 계정과 공개 엔진을 평가하고 64차원 벡터와 각 배치의 풀링 가중치를 저장한다."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from network import PlayEncoder
from torch.nn import functional as F

root = Path("data/attention")
out = Path("results/attention")
device = os.getenv("PLAY_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(4)
schema = json.loads((root / "features.json").read_text())
width = len(schema["common"])
real = pd.read_csv(root / "real.csv")
eng = pd.read_csv(root / "engines.csv")
actual = np.load(root / "real.npy")
offline = np.load(root / "engines.npy")
assert actual.shape == (2618, 40, width + 6) and offline.shape == (660, 40, width)
train = real.source.eq("train_clean")
assert set(real[train].group).isdisjoint(real[~train].group)
assert set(real[train].pair).isdisjoint(real[~train].pair)
ordinary = real[train & (real.y == 0)]
bot = real[train & (real.y == 1)]
control = real[~train & (real.y == 0)]
valid = real[real.source.eq("valid_clean") & (real.y == 1)]
external = real[real.source.eq("external")]
assert list(map(len, [ordinary, bot, control, valid, external])) == [1082, 874, 331, 208, 123]


def mass(s):
    return 1 / (s.nunique() * s.map(s.value_counts()).to_numpy())


def fold(omit):
    # 실제 계정만 비교할 때는 50:50, 공개 엔진 포함 시 50:25:25로 가중한다.
    w = actual.shape[2] if omit == "expanded" else width
    x = actual[:, :, :w]
    ids = np.r_[ordinary.index, bot.index]
    weights = [
        mass(ordinary.group) * 0.5,
        mass(bot.group) * (0.5 if omit in ("expanded", "shared") else 0.25),
    ]
    y = real.y.to_numpy()[ids]
    z = x[ids]
    if omit in ("expanded", "shared"):
        ev = x
        if omit == "shared":
            ev = np.concatenate([ev, offline])
    else:
        g = eng[eng.engine != omit]
        test = eng[eng.engine == omit]
        assert g.engine.nunique() == 11 and len(test) > 0 and not set(test.index) & set(g.index)
        z = np.concatenate([z, offline[g.index]])
        weights.append(mass(g.engine) * 0.25)
        y = np.r_[y, np.ones(len(g))]
        ev = np.concatenate([x[control.index], offline[test.index]])
    weights = np.concatenate(weights)
    assert np.isclose(weights.sum(), 1) and np.isclose(weights[y == 0].sum(), 0.5)
    return z, y, weights, ev


def fit(omit, initialize=None, destination=root):
    start = time.monotonic()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    raw, y, weights, ev = fold(omit)
    # 열별 평균과 표준편차는 학습 표본에서만 산출한다.
    mean = raw.mean((0, 1), dtype="float64").astype("float32")
    std = raw.std((0, 1), dtype="float64").astype("float32")
    std[std < 1e-5] = 1

    def prep(x):
        return torch.tensor(((x - mean) / std).clip(-6, 6), device=device, dtype=torch.float32)

    x = prep(raw)
    target = torch.tensor(y, dtype=torch.float32, device=device)
    net = PlayEncoder(len(mean)).to(device)
    if initialize is not None:
        initialize(net, mean, std)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    losses = []
    # 고정 10회 반복. 평가 결과를 보고 중단 시점을 정하지 않는다.
    for epoch in range(10):
        net.train()
        ids = rng.choice(len(y), (int(np.ceil(len(y) / 192)), 192), replace=True, p=weights)
        losslist = []
        for idx in torch.tensor(ids, dtype=torch.long, device=device):
            opt.zero_grad(set_to_none=True)
            logit = net(x[idx])[0]
            loss = F.binary_cross_entropy_with_logits(logit, target[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losslist.append(loss.detach())
        losses.append(torch.stack(losslist).mean().item())
    net.eval()
    with torch.no_grad():

        def run(a):
            batch = [net(prep(b)) for b in np.array_split(a, int(np.ceil(len(a) / 192)))]
            return [torch.cat(items).cpu().numpy() for items in zip(*batch)]

        logit, vector, attn = run(ev)
        assert np.isfinite(logit).all() and vector.shape == (len(ev), 64)
        np.testing.assert_allclose(attn.sum(1), 1, atol=1e-5)
        # 평가 시 배치 순서만 섞는 민감도 확인. 변화량 열은 원래 배치에 붙여 둔다.
        shuffled = run(
            ev[
                np.arange(len(ev))[:, None],
                np.random.default_rng(42).permuted(np.tile(np.arange(40), (len(ev), 1)), axis=1),
            ]
        )[0]
    ckpt = dict(
        state=net.cpu().state_dict(),
        mean=torch.tensor(mean),
        std=torch.tensor(std),
        columns=(schema["common"] + schema["extra"])[: len(mean)],
        omit=omit,
        epochs=10,
        seed=42,
    )
    torch.save(ckpt, destination / (omit + ".pt"))
    np.savez_compressed(
        destination / (omit + ".npz"),
        logit=logit,
        vector=vector,
        pooling=attn,
        shuffled=shuffled,
        loss=losses,
    )
    print(omit, len(y), len(ev), round(losses[-1], 4), round(time.monotonic() - start, 1), flush=True)
