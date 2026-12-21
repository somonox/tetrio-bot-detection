"""공개 집계 검산 또는 별도 ZIP에서 독립 실행. 기존 결과와 최종 평가 입력은 건드리지 않는다."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from counts import aggregate, read
from report_check import check, require, same

ROOT = Path(__file__).resolve().parent


def extract(archive, folder, full):
    manifest = json.loads((ROOT / "reference/inputs.json").read_text())
    with zipfile.ZipFile(archive) as z:
        require(sorted(z.namelist()) == sorted(manifest), "비공개 ZIP 파일 목록 불일치")
        for name, digest in manifest.items():
            if not full and (name.count("/") > 1 or name.endswith("train_windows.csv")):
                continue
            target = (folder / name).resolve()
            require(target.is_relative_to(folder / "data"), "입력 파일 경로 오류")
            blob = z.read(name)
            require(hashlib.sha256(blob).hexdigest() == digest, f"입력 체크섬 불일치 {name}")
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(blob)


def compare(folder, name):
    expected = read(ROOT / name)
    actual = read(folder / name)
    if name == "results/pretrain/scoreboard.csv":
        for rows in (expected, actual):
            rows.sort(key=lambda v: (v["model"], v["engine"]))
    require(len(actual) == len(expected) > 0, f"{name} 행 수 불일치")
    for i, (a, b) in enumerate(zip(actual, expected), 2):
        require(a.keys() == b.keys(), f"{name} 열 불일치")
        for k in a:
            require(same(a[k], b[k]), f"{name} {i}행 {k}열 재현값 {a[k]}, 기준값 {b[k]}")
    print(f"일치 {name} ({len(actual)}행)", flush=True)
    return len(actual)


def verify_inputs(data):
    parts = []
    for file, n, accounts, games in [
        ("train_clean", 2282, 9, 215),
        ("valid_clean", 500, 4, 58),
        ("final_scores", 754, 5, 55),
    ]:
        rows = read(data / (file + ".csv"))
        require(len(rows) == n and sum(int(r["y"]) for r in rows) == n // 2, file)
        ids = [{r[c] for r in rows} for c in ("group", "match", "pair")]
        require([len(x) for x in ids] == [accounts, games, n // 2], file + " 분할 수")
        require(all(a.isdisjoint(b) for prev in parts for a, b in zip(ids, prev)), file + " 분할 겹침")
        parts.append(ids)


def verify_cases(data):
    valid = read(data / "valid_scores.csv")
    external = read(data / "external.csv")
    other = read(data / "transfer_scores.csv")
    train = read(data / "train_clean.csv")
    (a,) = [r for r in valid if r["pair"] == "608" and r["y"] == "0"]
    (b,) = [r for r in other if r["pair"] == "14" and r["y"] == "1"]
    (c,) = [r for r in external if r["pair"] == "14" and r["y"] == "1"]
    require(
        round(float(a["RF"]) + 0.5, 2) == 0.55
        and float(a["drop_rate"]) * 20 == 40
        and float(a["reverse_rate"]) * 40 == 1,
        "검증 오판 사례",
    )
    require(sum(r["y"] == "0" and float(r["reverse_rate"]) <= 0.025 for r in train) == 1, "방향 전환")
    require(
        round(float(b["SVM"]), 3) == -0.153 and round(float(b["RF"]) + 0.5, 2) == 0.89, "외부 오판 사례"
    )
    require(
        float(c["drop_rate"]) == 4.85 and max(float(r["drop_rate"]) for r in train) == 3.85, "속도 범위"
    )
    print("분할 및 두 오판 사례 확인")


def train(archive, full):
    os.umask(0o077)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
    print("출력 폴더", folder.relative_to(ROOT), flush=True)
    extract(archive, folder, full)
    verify_inputs(folder / "data")

    def run(name):
        print("실행", name, flush=True)
        subprocess.run([sys.executable, str(ROOT / "src" / name)], cwd=folder, check=True)

    for name in ["study.py", "check.py", "verify_final.py"]:
        run(name)
    verify_cases(folder / "data")
    require(
        aggregate(folder / "data") == json.loads((ROOT / "reference/counts.json").read_text()),
        "분류 집계 오류",
    )
    require(
        json.loads((folder / "results/final.json").read_text())
        == json.loads((ROOT / "results/final.json").read_text()),
        "최종 예측 검산 오류",
    )
    tables = ["scoreboard.csv"] + [
        "results/" + key + ".csv"
        for key in [
            "ablation",
            "depth",
            "depth_board",
            "importance",
            "thresholds",
            "train_medians",
            "transfer",
        ]
    ]
    if full:
        for d in ["github", "pretrain"]:
            (folder / "results" / d).mkdir()
        path = "results/github/features.csv"
        shutil.copyfile(ROOT / path, folder / path)
        for s in ["augment.py", "check_augmentation.py", "github/lobo.py", "pretrain/reproduce.py"]:
            run(s)
        tables += [
            "results/" + key + ".csv"
            for key in [
                "augmentation/scoreboard",
                "augmentation/cross_validation",
                "lobo/scoreboard",
                "pretrain/forecast37",
                "pretrain/scoreboard",
            ]
        ]
    n = sum(compare(folder, table) for table in tables)
    figs = ["key_cv", "drop_rate", "ranking", "depth", "confusion"]
    exact = 0
    for name in figs:
        path = "results/" + name + ".png"
        raw = (folder / path).read_bytes()
        require(raw.startswith(b"\x89PNG"), "그림 누락 " + name)
        exact += raw == (ROOT / path).read_bytes()
    print(f"그림 5개 생성, PNG 파일 일치 {exact}/5 (글꼴 및 백엔드 의존)")
    if full:
        check(folder)
    return {
        "mode": "full" if full else "main",
        "tables": len(tables),
        "rows": n,
        "identical_png": exact,
        "final": "saved scores only",
        "status": "PASS",
    }, folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--main", type=Path, metavar="ZIP", help="주 실험과 최종 예측 검산")
    g.add_argument(
        "--full", type=Path, metavar="ZIP", help="주 실험, 증강, 12종 교차검증 및 37열 사전학습"
    )
    args = p.parse_args()
    require(__debug__, "-O 없이 실행하세요.")
    print("공개 집계 검산", flush=True)
    check()
    if args.main or args.full:
        summary, folder = train(args.main or args.full, bool(args.full))
        (folder / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(summary)
    else:
        print("PASS | 공개 집계만 검산했습니다. 모델을 재학습하지 않았습니다.")
