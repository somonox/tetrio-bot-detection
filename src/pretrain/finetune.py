"""기존 분류기의 분할·표본 순서·학습 설정을 유지하고 초기 인코더만 교체한다."""

from pathlib import Path

import torch

dest = Path("data/pretrain")


def transfer(net, mean, std):
    pack = torch.load(dest / f"forecast{len(mean)}.pt", map_location="cpu", weights_only=True)
    # 풀링·분류 헤드는 기존 실험과 같은 초기값을 유지한다.
    state = {k[4:]: v for k, v in pack["weights"].items() if k.startswith(("net.embed.", "net.layers."))}
    # 미세조정 표준화 기준이 달라도 선형 투영값을 보존한다. 극단치 절단 전의 항등식이다.
    w = state["embed.weight"]
    state["embed.bias"] = state["embed.bias"] + w @ ((torch.tensor(mean) - pack["mean"]) / pack["std"])
    state["embed.weight"] = w * (torch.tensor(std) / pack["std"])[None, :]
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not unexpected and all(k == "pos" or k.startswith(("head.", "pool.")) for k in missing)
