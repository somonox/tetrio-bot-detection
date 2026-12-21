"""보고서 4쪽의 실전 37열 조건 두 개를 처음부터 학습한다."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))

import numpy as np
import pandas as pd
from finetune import dest, transfer
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from train import control, external, fit, root, valid

from pretrain import device, run


def metrics(model, name, p, n):
    yy = np.r_[np.ones(len(p)), np.zeros(len(n))]
    s = np.r_[p, n]
    order = np.random.default_rng(42).permutation(len(s))
    top = order[np.argsort(-s[order], kind="stable")[:20]]
    cut = s[top[-1]]
    low = yy[s > cut].sum() + max(0, 20 - (s > cut).sum() - ((s == cut) & (yy == 0)).sum())
    fplimit = np.sort(n)[::-1][6]
    tp = int((p > 0.5).sum())
    fp = int((n > 0.5).sum())
    return dict(
        model=model,
        engine=name,
        n=len(p),
        tp=tp,
        neg=len(n),
        fp=fp,
        recall=tp / len(p),
        fpr=fp / len(n),
        auc=roc_auc_score(yy, s),
        hits=int(yy[top].sum()),
        min_hits=int(low),
        tp6=int((p > fplimit).sum()),
        fp6=int((n > fplimit).sum()),
    )


def main():
    print("학습 장치", device, flush=True)
    run(37)
    rows = []
    for name, init, directory in [("scratch", None, root), ("transfer", transfer, dest)]:
        fit("expanded", init, directory)
        with np.load(directory / "expanded.npz") as model:
            score = expit(model["logit"].astype(float))
        for engine, items in [("bot_A", valid), ("bot_B", external)]:
            rows.append(
                dict(task="expanded", **metrics(name, engine, score[items.index], score[control.index]))
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv("results/pretrain/scoreboard.csv", index=False)


if __name__ == "__main__":
    main()
