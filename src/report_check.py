"""보고서에 인쇄한 반올림 값과 기초 집계를 대조한다. 표준 라이브러리만 사용."""

import json
import math
from pathlib import Path

from counts import read

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-9)
    except (ValueError, TypeError):
        return False


def verify_scores(row, c):
    tp, fp, tn, fn = (c[k] for k in ("tp", "fp", "tn", "fn"))
    pos = tp + fn
    neg = tn + fp
    metrics = dict(
        n=pos + neg,
        precision=tp / max(tp + fp, 1),
        recall=tp / pos,
        f1=2 * tp / (2 * tp + fp + fn),
        auc=(c["wins"] + 0.5 * c["ties"]) / (pos * neg),
        p20=c["hits"] / 20,
        lift=c["hits"] / 20 * (pos + neg) / pos,
    )
    for k in ("tp", "fp", "tn", "fn", "hits", "boundary_ties"):
        metrics[k] = c[k]
    for key, value in metrics.items():
        require(same(row[key], value), f"{row['model']} {key}: {row[key]} != {value}")


def check(folder=ROOT):
    results = folder / "results"
    counts = json.loads((ROOT / "reference/counts.json").read_text())
    board = read(folder / "scoreboard.csv")
    rf = {r["model"]: r for r in board}
    expected = {"LR": 20, "SVM": 20, "Tree": 20, "RF": 20, "Rule": 1, "None": 0}
    require(len(board) == 6 and set(rf) == set(expected), "순위표 모델 목록")
    for k, hits in expected.items():
        r = rf[k]
        verify_scores(r, counts["valid"][k])
        require(
            int(r["hits"]) == hits and int(r["rank"]) == 1 + sum(v > hits for v in expected.values()), k
        )
    print("검증 500건 | 네 모델 20/20, 사람 규칙 1/20, 미검토 0건")
    med = {r[""]: r for r in read(results / "train_medians.csv")}
    for key, vals in [
        ("key_cv", [0.860, 1.209]),
        ("drop_rate", [2.05, 2.05]),
        ("drop_cv", [0.609, 0.125]),
    ]:
        require([round(float(med[key][i]), 3) for i in ("0", "1")] == vals, key)
    depth = read(results / "depth.csv")
    require(
        [
            (r["depth"], round(float(r["train"]), 3), round(float(r["valid"]), 3))
            for r in [depth[0], depth[-1]]
        ]
        == [("1", 0.994, 1.0), ("all", 1.0, 0.998)],
        "깊이 실험",
    )
    imp = {
        r["feature"]: round(float(r["f1_drop"]), 3)
        for r in read(results / "importance.csv")
        if r["model"] == "RF"
    }
    require(imp["reverse_rate"] == 0.105 and imp["key_entropy"] == 0.015, "중요도")
    th = [
        (r["fp"], r["fn"])
        for r in read(results / "thresholds.csv")
        if r["model"] == "RF" and float(r["threshold"]) >= 0
    ]
    require(th == [("1", "0"), ("0", "0"), ("0", "1")], "임계값")
    ab = [r for r in read(results / "ablation.csv") if r["model"] == "SVM" and r["case"] == "actions"]
    require(len(ab) == 1 and float(ab[0]["f1"]) == 1.0, "조작만 사용한 SVM")
    print("탐색 통계, 트리 깊이, 변수 중요도, 임계값과 조작 변수 비교 일치")
    other = {
        r["model"]: r
        for r in read(results / "transfer.csv")
        if r["setting"] == "all" and float(r["threshold"]) == 0
    }
    for k, c in counts["transfer"].items():
        verify_scores(other[k], c)
    for k, tp, fp in [("LR", 128, 1), ("Tree", 131, 1), ("RF", 131, 1), ("SVM", 21, 0)]:
        r = other[k]
        require((int(r["tp"]), int(r["fp"]), int(r["hits"])) == (tp, fp, 20), k + " 외부 비교")
    print("다른 봇 | RF 131/131, 오탐 1/395, SVM 21/131, 오탐 0/395")
    final = json.loads((results / "final.json").read_text())
    verify_scores(final, counts["final"]["score"])
    require(
        [
            final[k]
            for k in ("n", "tp", "tn", "fp", "fn", "hits", "lift", "boundary_ties", "accounts", "matches")
        ]
        == [754, 377, 377, 0, 0, 20, 2, 290, 2, 13],
        "최종 평가",
    )
    print("저장된 최종 결과 | 적중 20/20, TP 377, TN 377, FP 0, FN 0, 무작위 대비 2배")
    folds = read(results / "lobo/scoreboard.csv")
    for mode, tp, fpr in [("single", 141, 0.25), ("multi", 586, 2.19)]:
        rows = [r for r in folds if r["mode"] == mode]
        require(
            len(rows) == len({r["engine"] for r in rows}) == 12 and sum(int(r["n"]) for r in rows) == 660,
            mode,
        )
        require(sum(int(r["tp"]) for r in rows) == tp and all(int(r["neg"]) == 395 for r in rows), mode)
        require(round(100 * sum(int(r["fp"]) for r in rows) / (12 * 395), 2) == fpr, mode)
    print("공개 12종 | 141/660 → 586/660, 평균 오탐률 0.25% → 2.19%")
    neural = read(results / "pretrain/scoreboard.csv")
    require(
        {
            r["model"]: (int(r["n"]), int(r["tp"]), int(r["neg"]), int(r["fp"]))
            for r in neural
            if r["engine"] == "bot_B"
        }
        == {"scratch": (123, 99, 331, 21), "transfer": (123, 95, 331, 15)},
        "사전학습",
    )
    print("실전 40개 배치 | 탐지 99 → 95/123, 오탐 21 → 15/331")
