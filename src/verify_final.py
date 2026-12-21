"""이미 확정한 점수의 순서와 라벨만으로 최종 집계를 검산한다."""

import json
from pathlib import Path

from counts import counts, read

rows = read("data/final_scores.csv")
assert len(rows) == 754
top = sorted(rows, key=lambda x: -float(x["score"]))[:20]
assert top == sorted([x for x in rows if x["selected"] == "True"], key=lambda x: -float(x["score"]))
v = counts(rows, "score")
tp, tn, fp, fn = (v[k] for k in ["tp", "tn", "fp", "fn"])
pos = tp + fn
neg = tn + fp
result = dict(
    model="RF",
    groups=len({x["group"] for x in rows}),
    games=len({x["match"] for x in rows}),
    n=len(rows),
    precision=tp / (tp + fp),
    recall=tp / pos,
    f1=2 * tp / (2 * tp + fp + fn),
    auc=(v["wins"] + 0.5 * v["ties"]) / (pos * neg),
    tn=tn,
    fp=fp,
    fn=fn,
    tp=tp,
    hits=v["hits"],
    p20=v["hits"] / 20,
    lift=v["hits"] / 20 * len(rows) / pos,
    boundary_ties=v["boundary_ties"],
    accounts=len({x["group"] for x in top}),
    matches=len({x["match"] for x in top}),
    threshold=0.0,
)
Path("results/final.json").write_text(json.dumps(result, indent=2))
print("기존 최종 예측 집계", result)
