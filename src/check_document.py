"""7쪽 보고서 DOCX의 표와 내장 그림을 재현 결과와 직접 대조한다."""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from counts import read
from report_check import require


def check(path, run):
    with ZipFile(path) as doc:
        body = ElementTree.fromstring(doc.read("word/document.xml"))
        figures = {
            doc.read(k) for k in doc.namelist() if k.startswith("word/media/") and k.endswith(".png")
        }
    tables = [
        [["".join(c.itertext()) for c in r.findall("./{*}tc")] for r in t.findall("./{*}tr")]
        for t in body.findall(".//{*}tbl")
    ]

    def table(header):
        matches = [rows[1:] for rows in tables if rows[0][0] == header]
        require(len(matches) == 1, f"보고서 표 확인 필요 {header}")
        return matches[0]

    rows = table("순위")
    board = read(run / "scoreboard.csv")
    require(len(rows) == len(board) == 6, "순위표 행")
    labels = {
        "LR": "로지스틱 회귀",
        "Tree": "결정트리",
        "RF": "랜덤포레스트",
        "SVM": "SVM",
        "Rule": "사람 규칙",
        "None": "아무것도 안 함",
    }
    for row, ref in zip(rows, board):
        require(
            row[:2] == [ref["rank"], labels[ref["model"]]]
            and row[3:] == [f"{float(ref[k]):.3f}" for k in ("precision", "recall", "f1", "auc", "p20")],
            row[1],
        )
    root = run / "results"
    th = [r for r in read(root / "thresholds.csv") if r["model"] == "RF" and float(r["threshold"]) >= 0]
    require(
        table("RF의 봇 확률")
        == [
            [
                f"{float(r['threshold']) + 0.5:.1f} 초과",
                f"{float(r['precision']):.3f}",
                f"{float(r['recall']):.3f}",
                r["fp"],
                r["fn"],
            ]
            for r in th
        ],
        "임계값",
    )
    final = json.loads((root / "final.json").read_text())
    require(
        table("실제 유형")
        == [
            [label, str(final[k]), str(final[j]), str(final[k] + final[j])]
            for label, k, j in [("등록 봇", "tp", "fn"), ("일반 계정", "fp", "tn")]
        ],
        "최종 혼동행렬",
    )
    other = [
        r
        for r in read(root / "transfer.csv")
        if r["setting"] == "all" and float(r["threshold"]) == 0 and r["model"] != "Rule"
    ]
    require(
        [row[1:] for row in table("모델")]
        == [[r["tp"], r["fn"], r["fp"], r["hits"] + "/20"] for r in other],
        "다른 봇",
    )
    rf = next(r for r in other if r["model"] == "RF")
    checkvals = [
        f"{final['recall']:.0%}",
        f"{20 * (final['tp'] + final['fn']) / final['n']:.0f}건",
        f"{int(rf['fp']) / (int(rf['fp']) + int(rf['tn'])):.3%}",
    ]
    require([r[1] for r in table("숫자")] == checkvals, "검산표")
    print("DOCX 표 5개 일치")
    expected = {
        (root / (n + ".png")).read_bytes()
        for n in ["key_cv", "drop_rate", "ranking", "depth", "confusion"]
    }
    require(
        len(expected) == 5 and expected.issubset(figures),
        "DOCX 내장 그림의 바이트가 다릅니다. 글꼴과 렌더러를 확인하세요.",
    )
    print("DOCX 내장 그림 5개 일치")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("python3 src/check_document.py REPORT.docx runs/run-...")
    check(Path(sys.argv[1]), Path(sys.argv[2]))
