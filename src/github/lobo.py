"""공개 엔진 한 종씩 완전히 제외하고 조작 5열로 평가한다. 기존 Test는 사용하지 않는다."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.metrics import roc_auc_score

from study import action, model, np, pd

out = Path("results/lobo")
out.mkdir(parents=True, exist_ok=True)
github = pd.read_csv("results/github/features.csv")[["engine", "seed", "route"] + action]
github["y"] = 1
sources = sorted(github.engine.unique())
assert len(sources) == 12 and len(github) == 1383
assert not github.duplicated(["engine", "seed", "route"]).any()
# 한 배치 시퀀스마다 내부 명령이 있으면 그 명령, 없으면 DAS 경로를 대표로 쓴다.
github["primary"] = github.route.eq("native") | (
    github.route.eq("das") & ~github.engine.isin(github.loc[github.route.eq("native"), "engine"])
)
primary = github[github.primary]
assert len(primary) == 660 and not primary.duplicated(["engine", "seed"]).any()
assert len(github.groupby(["engine", "seed"])) == len(primary)
a = pd.read_csv("data/train_clean.csv")
w = pd.read_csv("data/train_windows.csv")
tr = pd.concat([a, w[w.start_s > 0].sample(frac=1, random_state=42)], ignore_index=True)
va = pd.read_csv("data/valid_clean.csv")
neg = pd.concat([va[va.y == 0], pd.read_csv("data/extra.csv")], ignore_index=True)
other = pd.read_csv("data/external.csv")
inv = va[va.y == 1].copy()
assert len(neg) == 395 and neg.y.eq(0).all() and len(other) == 131 and other.y.eq(1).all()
assert len(tr) == 10472
for col in ["group", "match", "pair"]:
    assert set(tr[col]).isdisjoint(set(neg[col]) | set(inv[col]) | set(other[col]))
    assert set(other[col]).isdisjoint(set(neg[col]) | set(inv[col]))
assert all(np.isfinite(d[action]).all().all() for d in [tr, github, neg, inv, other])
assert len(action) == 5


def mass(d, key):
    # 목록 안에서 각 그룹의 가중치 합이 같고, 가중치 전체 합은 1이다.
    return 1 / (d[key].nunique() * d.groupby(key)[key].transform("size").to_numpy())


def fit(omit, mode):
    if mode == "single":
        weights = len(tr) / tr.group.nunique() / tr.groupby("group").group.transform("size")
        samples = tr
    else:
        g = github[github.engine != omit]
        assert mode == "multi" and omit not in set(g.engine) and g.engine.nunique() == 11
        # 같은 시드에 붙인 이동 방식의 수로 나누어 중복 가중을 방지한다.
        routes = g.groupby(["engine", "seed"]).route.transform("size")
        seed_counts = g.groupby("engine").seed.transform("nunique")
        gw = 1 / (routes * seed_counts * g.engine.nunique())
        assert np.allclose(gw.groupby(g.engine).sum(), 1 / g.engine.nunique())
        human = tr[tr.y == 0]
        own = tr[tr.y == 1]
        pieces = [human, g]
        weights = [0.5 * mass(human, "group")]
        # 일반, 합성 봇, 실제 봇에 50%, 25%, 25%의 가중치를 준다.
        pieces.append(own)
        weights.extend([0.25 * gw, 0.25 * mass(own, "group")])
        samples = pd.concat(pieces, ignore_index=True)
        weights = np.concatenate(weights) * len(samples)
        assert np.isclose(weights.sum(), len(samples))
        assert np.isclose(weights[samples.y == 0].sum(), len(samples) / 2)
    # 폴드마다 대체값과 스케일러를 새로 학습한다.
    rf = model("RF").fit(
        samples[action], samples.y, randomforestclassifier__sample_weight=np.asarray(weights)
    )
    return rf, len(samples)


def predict(m, d):
    return m.predict_proba(d[action])[:, 1]


def stats(pos, normal):
    p = np.asarray(pos)
    n = np.asarray(normal)
    tp = int((p > 0.5).sum())
    fp = int((n > 0.5).sum())
    fn = len(p) - tp
    y = np.r_[np.ones(len(p), int), np.zeros(len(n), int)]
    s = np.r_[p, n]
    idx = np.random.default_rng(42).permutation(len(s))
    top = idx[np.argsort(-s[idx], kind="stable")[:20]]
    cut = s[top[-1]]
    minimum = int(
        y[s > cut].sum() + max(0, 20 - int((s > cut).sum()) - int(((s == cut) & (y == 0)).sum()))
    )
    return dict(
        n=len(p),
        tp=tp,
        fn=fn,
        recall=tp / len(p),
        neg=len(n),
        fp=fp,
        fpr=fp / len(n),
        precision=tp / max(tp + fp, 1),
        f1=2 * tp / (2 * tp + fp + fn),
        auc=roc_auc_score(y, s),
        hits=int(y[top].sum()),
        min_hits=minimum,
        max_hits=min(20, len(p)),
    )


def run():
    rows = []
    single, _ = fit(None, "single")
    for mode in ("single", "multi"):
        for omit in sources:
            model_fit, n = (single, len(tr)) if mode == "single" else fit(omit, mode)
            test = primary[primary.engine == omit]
            row = stats(predict(model_fit, test), predict(model_fit, neg))
            rows.append(dict(mode=mode, engine=omit, route="primary", train_rows=n, **row))
        print(mode, "완료", flush=True)
    pd.DataFrame(rows).to_csv(out / "scoreboard.csv", index=False)


if __name__ == "__main__":
    run()
