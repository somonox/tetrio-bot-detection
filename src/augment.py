"""기존 RF의 네 가지 학습 조건을 비교한다. Test를 사용하지 않는다."""

from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut

from study import Path, main, metrics, model, np, pd, rank, score

out = Path("results/augmentation")
out.mkdir(exist_ok=True, parents=True)
base = pd.read_csv("data/train_clean.csv").assign(start_s=0)
windows = pd.read_csv("data/train_windows.csv")
valid = pd.read_csv("data/valid_clean.csv").assign(start_s=0)
other = (
    pd.concat(
        [pd.read_csv("data/external.csv"), valid[valid.y == 0], pd.read_csv("data/extra.csv")],
        ignore_index=True,
    )
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
    .assign(start_s=0)
)
ident = ["group", "match", "pair", "y"]
zero = windows[windows.start_s == 0].set_index(ident).sort_index()
ref = base.set_index(ident).sort_index()
assert zero.index.equals(ref.index)
np.testing.assert_allclose(zero[main], ref[main], atol=1e-12, rtol=1e-10)
# 첫 구간은 기존 데이터의 값과 순서를 유지한다.
later = windows[windows.start_s > 0].sample(frac=1, random_state=42).reset_index(drop=True)
expanded = pd.concat([base, later], ignore_index=True)
assert len(expanded) == 10472 and len(main) == 12
assert expanded.groupby(["pair", "start_s"]).y.agg(["size", "sum"]).eq([2, 1]).all().all()
for d in [valid, other]:
    for c in ["group", "pair", "match"]:
        assert not set(d[c]) & set(expanded[c])
for d in [expanded, valid, other]:
    assert np.isfinite(d[main]).all().all()
counts = pd.concat(
    [d.groupby("group").size() for d in [base, expanded]], axis=1, keys=["original", "augmented"]
)
counts["original_share"] = counts.original / len(base)
counts["augmented_share"] = counts.augmented / len(expanded)
counts["weighted_share"] = 1 / len(counts)
counts.to_csv(out / "weights.csv")


def fit(d, weighted):
    rf = model("RF")
    kw = {}
    if weighted:
        # 학습용 묶음별 총 가중치를 같게 한다. 매 폴드에서 다시 계산한다.
        w = len(d) / d.group.nunique() / d.groupby("group").group.transform("size")
        assert np.allclose(w.groupby(d.group).sum(), len(d) / d.group.nunique())
        assert np.isclose(w[d.y == 1].sum(), len(d) / 2)
        kw = {"randomforestclassifier__sample_weight": w.to_numpy()}
    return rf.fit(d[main], d.y, **kw)


def describe(d, s):
    y = d.y.to_numpy()
    pred = s > 0
    fp = ((y == 0) & pred).sum()
    fn = ((y == 1) & ~pred).sum()
    return dict(
        n=len(y),
        fp=fp,
        fn=fn,
        fpr=fp / (y == 0).sum(),
        recall=1 - fn / (y == 1).sum(),
        f1=f1_score(y, pred),
        error_games=d.loc[pred != y, "match"].nunique(),
    )


def ordered(d, s):
    q = metrics(d, s)
    cut = s[rank(s)[-1]]
    y = d.y.to_numpy()
    above = s > cut
    tied = s == cut
    min_hits = y[above].sum() + max(0, 20 - above.sum() - (tied & (y == 0)).sum())
    return dict(
        **q, fpr=q["fp"] / (q["fp"] + q["tn"]), min_hits=min_hits, brier=np.mean((s + 0.5 - y) ** 2)
    )


configs = [
    ("base", base, False),
    ("weights", base, True),
    ("windows", expanded, False),
    ("both", expanded, True),
]
table = []
cv = []
folds = []
samples = {"valid": valid, "other_bot": other, "cv_first": base, "cv_later": later}
saved = {k: d[ident + ["start_s"]].copy() for k, d in samples.items()}
for label, tr, weighted in configs:
    rf = fit(tr, weighted)
    for key, d in [("valid", valid), ("other_bot", other)]:
        s = score(rf, d[main])
        table.append(dict(condition=label, evaluation=key, train_n=len(tr), **ordered(d, s)))
        saved[key][label] = s + 0.5
    print(label, [(r["evaluation"], r["fp"], r["fn"], r["hits"]) for r in table[-2:]], flush=True)
pd.DataFrame(table).to_csv(out / "scoreboard.csv", index=False)
# 상대 한 계정씩 순서대로 제외한다. 양쪽 플레이와 그 모든 시간창을 함께 제외한다.
for label, tr, weighted in configs:
    preds = {key: np.full(len(samples[key]), np.nan) for key in ["cv_first", "cv_later"]}
    for train_i, held_i in LeaveOneGroupOut().split(tr, groups=tr.group):
        fitdata = tr.iloc[train_i]
        g = tr.group.iloc[held_i[0]]
        assert g not in set(fitdata.group)
        rf = fit(fitdata, weighted)
        for key in preds:
            d = samples[key]
            mask = (d.group == g).to_numpy()
            if not mask.any():
                continue
            hold = d[mask]
            assert not set(fitdata.pair) & set(hold.pair)
            s = score(rf, hold[main])
            preds[key][mask] = s
            folds.append(dict(condition=label, evaluation=key, group=g, **describe(hold, s)))
    for key, s in preds.items():
        assert np.isfinite(s).all()
        saved[key][label] = s + 0.5
        group_stats = pd.DataFrame(
            [x for x in folds if x["condition"] == label and x["evaluation"] == key]
        )
        cv.append(
            dict(
                condition=label,
                evaluation=key,
                **describe(samples[key], s),
                macro_f1=group_stats.f1.mean(),
                macro_fpr=group_stats.fpr.mean(),
                macro_recall=group_stats.recall.mean(),
                worst_f1=group_stats.f1.min(),
            )
        )
    print(label, "교차검증 완료", flush=True)
pd.DataFrame(cv).to_csv(out / "cross_validation.csv", index=False)
pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
for k, d in saved.items():
    d.to_csv("data/aug_" + k + ".csv", index=False, float_format="%.17g")
