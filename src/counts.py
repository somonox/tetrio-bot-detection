"""가명 예측에서 계정이나 행별 점수가 없는 검산용 합계를 만든다."""

import csv
from collections import Counter
from pathlib import Path


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counts(rows, key, skip=False):
    # 두 클래스에서 하나씩 뽑은 모든 쌍에 대해 우위와 동점을 센다.
    ordered = sorted(rows, key=lambda x: -float(x[key]))
    top = [] if skip else ordered[:20]
    cm = Counter((int(x["y"]), float(x[key]) > 0) for x in rows)
    by_score = {0: Counter(), 1: Counter()}
    for x in rows:
        by_score[int(x["y"])][float(x[key])] += 1
    wins = ties = below = 0
    for value in sorted(set(by_score[0]) | set(by_score[1])):
        pos, neg = by_score[1][value], by_score[0][value]
        wins += pos * below
        ties += pos * neg
        below += neg
    return dict(
        tp=cm[1, True],
        fp=cm[0, True],
        tn=cm[0, False],
        fn=cm[1, False],
        hits=sum(int(x["y"]) for x in top),
        wins=wins,
        ties=ties,
        boundary_ties=sum(float(x[key]) == float(top[-1][key]) for x in rows) if top else 0,
    )


def aggregate(folder):
    out = {}
    for name, keys in [
        ("valid", ["LR", "Tree", "RF", "SVM", "Rule", "None"]),
        ("transfer", ["LR", "Tree", "RF", "SVM", "Rule"]),
        ("final", ["score"]),
    ]:
        rows = read(folder / (name + "_scores.csv"))
        out[name] = {k: counts(rows, k, k == "None") for k in keys}
    return out
