"""기준선과 네 모델을 같은 검증 표본으로 평가한다."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

out = Path("results")
out.mkdir(exist_ok=True)
for font in ["Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
    if font in font_manager.get_font_names():
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update(
    {"axes.spines.right": False, "axes.spines.top": False, "axes.unicode_minus": False, "font.size": 11}
)
blue, green = "#26569c", "#00786e"
timing = "key_cv key_entropy short_share drop_rate drop_cv pause_share burst_share".split()
action = "hold_rate turn_rate half_rate move_rate reverse_rate".split()
field = "height holes roughness chain attack".split()
main = timing + action
names = ["LR", "Tree", "RF", "SVM"]


def model(name, depth=5):
    m = {
        "LR": LogisticRegression(max_iter=2000, random_state=42),
        "Tree": DecisionTreeClassifier(max_depth=depth, random_state=42),
        "RF": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2),
        "SVM": SVC(random_state=42),
    }[name]
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)


def score(m, x):
    if hasattr(m, "decision_function"):
        return m.decision_function(x)
    return m.predict_proba(x)[:, 1] - 0.5


def rank(s):
    # CSV를 분할 시 무작위로 섞었다. 동점은 그 순서로 푼다.
    return np.argsort(-np.asarray(s), kind="stable")[:20]


def metrics(d, s, t=0, skip=False):
    y = d.y.to_numpy()
    pred = s > t
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    top = rank(s) if not skip else []
    hits = int(y[top].sum())
    cut = s[top[-1]] if len(top) else np.nan
    return dict(
        n=len(y),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred),
        f1=f1_score(y, pred),
        auc=roc_auc_score(y, s),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        hits=hits,
        p20=hits / 20,
        lift=hits / 20 / y.mean(),
        boundary_ties=(s == cut).sum(),
        accounts=d.iloc[top].group.nunique(),
        matches=d.iloc[top].match.nunique(),
        threshold=t,
    )


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / (name + ".png"), dpi=175, bbox_inches="tight")
    plt.close(fig)


def eda(a):
    a.groupby("y")[main].median().T.to_csv(out / "train_medians.csv")
    for key, title in [("key_cv", "키 입력 간격의 변동계수"), ("drop_rate", "초당 하드드롭 입력 수")]:
        fig, ax = plt.subplots(figsize=(5.2, 2.65))
        bins = np.linspace(a[key].min(), a[key].max() + 0.01, 34)
        for i, label, color in [(0, "상대 계정", blue), (1, "봇", green)]:
            x = a.loc[a.y == i, key]
            ax.hist(x, bins, weights=np.full(len(x), 100 / len(x)), label=label, alpha=0.68, color=color)
        ax.set(xlabel=title, ylabel="집단 내 비율 (%)")
        ax.legend(frameon=False)
        save(fig, key)


def run():
    a, b = [pd.read_csv("data/" + k + "_clean.csv") for k in ("train", "valid")]
    assert not set(a.group) & set(b.group) and not set(a.pair) & set(b.pair)
    assert not a[main].isna().any().any() and not b[main].isna().any().any()
    eda(a)
    # 규칙의 일반 이진 판정은 Train 중앙값, 검토 순서는 작은 변동계수부터다.
    scores = {"None": np.zeros(len(b)), "Rule": a.key_cv.median() - b.key_cv.to_numpy()}
    rows = [dict(model=k, **metrics(b, s, skip=k == "None")) for k, s in scores.items()]
    trained = {}
    for k in names:
        m = model(k).fit(a[main], a.y)
        trained[k] = m
        scores[k] = score(m, b[main])
        rows.append(dict(model=k, **metrics(b, scores[k])))
    table = pd.DataFrame(rows)
    table["rank"] = table.p20.rank(method="min", ascending=False).astype(int)
    table.sort_values("rank", kind="stable").to_csv("scoreboard.csv", index=False, float_format="%.8g")
    external(a, b, trained)
    print(
        table[
            [
                "model",
                "precision",
                "recall",
                "f1",
                "auc",
                "hits",
                "boundary_ties",
                "accounts",
                "matches",
                "fp",
                "fn",
            ]
        ].to_string(index=False),
        flush=True,
    )
    audit = b[["pair", "group", "match", "y"] + main].copy()
    for k, s in scores.items():
        audit[k] = s
    audit.to_csv("data/valid_scores.csv", index=False, float_format="%.17g")
    fig, ax = plt.subplots(figsize=(6, 2.45))
    bars = ax.barh(["미검토", "사람 규칙"] + names, table.hits, color=[blue] * 2 + [green] * 4)
    ax.bar_label(bars, padding=4)
    ax.axvline(19, ls="--", color="#ce7115")
    ax.set(xlim=(0, 22), xlabel="검토 예산 20건 중 적중 건수  (점선은 목표 19건)")
    save(fig, "ranking")
    deep = []
    for depth in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, None]:
        m = model("Tree", depth).fit(a[main], a.y)
        deep.append(
            dict(
                depth=depth or "all",
                **{key: f1_score(d.y, score(m, d[main]) > 0) for key, d in [("train", a), ("valid", b)]},
            )
        )
    z = pd.DataFrame(deep)
    z.to_csv(out / "depth.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 2.65))
    for key, color in [("train", blue), ("valid", green)]:
        ax.plot(z.depth.astype(str), z[key], "o-", label=key, color=color)
    ax.set(xlabel="최대 깊이 (all은 제한 없음)", ylabel="F1")
    ax.legend(frameon=False)
    save(fig, "depth")
    imp = []
    thresholds = []
    sub = []
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.25))
    for ax, k in zip(axes, names):
        m = trained[k]
        s = scores[k]
        mat = confusion_matrix(b.y, s > 0)
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=len(b) / 2)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["상대", "봇"],
            yticklabels=["상대", "봇"],
            title=k,
            xlabel="예측",
        )
        for (i, j), x in np.ndenumerate(mat):
            ax.text(j, i, str(x), ha="center", va="center", color="white" if x > len(b) / 4 else "black")
        for t in [-0.4, -0.2, 0, 0.2, 0.4]:
            thresholds.append(dict(model=k, **metrics(b, s, t)))
        r = permutation_importance(m, b[main], b.y, n_repeats=5, random_state=42, scoring="f1")
        for col, v in zip(main, r.importances_mean):
            imp.append(dict(model=k, feature=col, f1_drop=v))
        for g in b.group.unique():
            mask = b.group == g
            sub.append(dict(model=k, n=mask.sum(), f1=f1_score(b[mask].y, s[mask] > 0)))
    axes[0].set_ylabel("실제")
    save(fig, "confusion")
    for fn, records in [("importance", imp), ("thresholds", thresholds), ("account", sub)]:
        pd.DataFrame(records).to_csv(out / (fn + ".csv"), index=False)

    # 두 행이 모두 남는 조건으로만 보조 비교한다.
    def matched(d):
        return d[d.groupby("pair").drop_rate.transform(lambda x: x.max() - x.min()) <= 0.20 + 1e-9]

    am, bm = matched(a), matched(b)
    af, bf = [d.dropna(subset=field) for d in (a, b)]
    cases = [
        ("full", a, b, main),
        ("timing", a, b, timing),
        ("actions", a, b, action),
        ("matched", am, bm, main),
        ("verified_full", af, bf, main),
        ("board", af, bf, field),
    ]
    ab = []
    for label, tr, va, cols in cases:
        if len(va) < 20 or len(tr) < 20:
            continue
        for k in names:
            m = model(k).fit(tr[cols], tr.y)
            ab.append(dict(case=label, model=k, train=len(tr), **metrics(va, score(m, va[cols]))))
    pd.DataFrame(ab).to_csv(out / "ablation.csv", index=False)


def external(a, b, trained):
    # 같은 일반 계정 250건과 추가 145건을 음성으로 둔다. 다른 봇과 맞붙은 자체 봇은 제외한다.
    pos = pd.read_csv("data/external.csv")
    neg = pd.concat([b[b.y == 0], pd.read_csv("data/extra.csv")], ignore_index=True)
    v = pd.concat([pos, neg], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    rows = []
    audit = v[["match", "pair", "group", "y"]].copy()
    for setting, cols in [
        ("all", main),
        ("timing", timing),
        ("actions", action),
        ("drop_only", timing[3:]),
    ]:
        for k in (["Rule"] if setting == "all" else []) + names:
            if k == "Rule":
                s = a.key_cv.median() - v.key_cv.to_numpy()
            else:
                m = trained[k] if setting == "all" else model(k).fit(a[cols], a.y)
                s = score(m, v[cols])
            if setting == "all":
                audit[k] = s
            for t in [-0.4, -0.2, 0, 0.2, 0.4] if setting == "all" and k != "Rule" else [0]:
                rows.append(dict(setting=setting, model=k, **metrics(v, s, t)))
    z = pd.DataFrame(rows)
    z.to_csv(out / "transfer.csv", index=False)
    audit.to_csv("data/transfer_scores.csv", index=False, float_format="%.17g")
    print(
        z[(z.threshold == 0) & (z.setting == "all")][
            ["model", "tp", "fp", "fn", "hits", "auc", "matches"]
        ].to_string(index=False)
    )
    # 보드만 쓸 때의 깊이 효과도 같은 사전 예상에 따라 기록한다.
    tr, va = [d.dropna(subset=field) for d in (a, b)]
    deep = []
    for depth in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, None]:
        m = model("Tree", depth).fit(tr[field], tr.y)
        deep.append(
            dict(
                depth=depth or "all",
                **{
                    key: f1_score(d.y, score(m, d[field]) > 0)
                    for key, d in [("train", tr), ("valid", va)]
                },
            )
        )
    z = pd.DataFrame(deep)
    z.to_csv(out / "depth_board.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 2.65))
    for key, color in [("train", blue), ("valid", green)]:
        ax.plot(z.depth.astype(str), z[key], "o-", label=key, color=color)
    ax.set(xlabel="보드 특성 트리 최대 깊이", ylabel="F1")
    ax.legend(frameon=False)
    save(fig, "depth_board")


if __name__ == "__main__":
    run()
