"""저장된 예측으로 모든 조건의 분류 결과를 독립 검산한다."""

import csv
from collections import Counter
from math import isclose
from pathlib import Path


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


root = Path("results/augmentation")
rows = read(root / "scoreboard.csv") + read(root / "cross_validation.csv")
for key in ["valid", "other_bot", "cv_first", "cv_later"]:
    d = read("data/aug_" + key + ".csv")
    if key in ["valid", "other_bot"]:
        old = read("data/" + ("valid" if key == "valid" else "transfer") + "_scores.csv")
        for x, y in zip(d, old, strict=True):
            assert all(x[c] == y[c] for c in ["group", "match", "pair", "y"])
            assert isclose(float(x["base"]), float(y["RF"]) + 0.5, abs_tol=1e-10)
    for rec in (x for x in rows if x["evaluation"] == key):
        k = rec["condition"]
        m = Counter((int(x["y"]), float(x[k]) > 0.5) for x in d)
        fp, fn, tp = m[0, True], m[1, False], m[1, True]
        assert (fp, fn) == (int(rec["fp"]), int(rec["fn"]))
        assert isclose(2 * tp / (2 * tp + fp + fn), float(rec["f1"]))
        if "hits" in rec:
            assert sum(int(x["y"]) for x in sorted(d, key=lambda r: -float(r[k]))[:20]) == int(
                rec["hits"]
            )
    print(key, "확인 완료")
