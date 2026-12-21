"""pandas나 sklearn을 쓰지 않고 검증 점수를 다시 계산한다. 학생의 검산과 별도다."""

import csv

rows = list(csv.DictReader(open("data/valid_scores.csv")))
for q in csv.DictReader(open("scoreboard.csv")):
    k = q["model"]
    top = sorted(rows, key=lambda r: -float(r[k]))[:20] if k != "None" else []
    hits = sum(int(x["y"]) for x in top)
    tp = sum(float(x[k]) > 0 and x["y"] == "1" for x in rows)
    fp = sum(float(x[k]) > 0 and x["y"] == "0" for x in rows)
    fn = sum(float(x[k]) <= 0 and x["y"] == "1" for x in rows)
    f1 = 2 * tp / (2 * tp + fp + fn)
    assert hits == int(q["hits"]) and fp == int(q["fp"]) and abs(f1 - float(q["f1"])) < 1e-7
    print(k, hits, fp, round(f1, 5))
hold = list(csv.DictReader(open("data/transfer_scores.csv")))
for q in csv.DictReader(open("results/transfer.csv")):
    if q["setting"] != "all" or float(q["threshold"]) != 0:
        continue
    k = q["model"]
    tp = sum(float(x[k]) > 0 and x["y"] == "1" for x in hold)
    fp = sum(float(x[k]) > 0 and x["y"] == "0" for x in hold)
    assert tp == int(q["tp"]) and fp == int(q["fp"])
    print("다른 봇", k, tp, fp)
