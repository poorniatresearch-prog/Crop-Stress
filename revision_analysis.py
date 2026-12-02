"""
revision_analysis.py: produces every number requested in the third-round editor letter.

Reproduces the released pipeline (Context_Aware_RL_Crop_Recommendation_OptionA_REVISED_v3.ipynb):
same split, CSI, state encoding, nearest-neighbour pseudo-targets (with self-exclusion of
training sources), tabular Q-learning, persistence, and the soil-moisture threshold rule.

It writes, to --out (default ./revision_outputs):
  01_primary_check.txt        seed-42 run; must match the paper (test MAE 0.165142 / 0.162626)
  02_target_composition.csv   unchanged / +1 / +2 pseudo-targets in train, validation, test   (Editor 2)
  03_unrestricted_nn.csv      class of the single nearest neighbour without the restriction   (Editor 2)
  04_fallback_and_unseen.csv  self-transition fallbacks; unseen / never-updated test states   (Editor 2, 3)
  05_table7_reproduction.csv  Table 7 for baselines trained on (A) the 20,000 training sources
                              and (B) all 148,413 training records; rounded to classes 0-4   (Editor 3)
  06_bootstrap.csv            paired bootstrap of MAE differences vs Q-learning (1,000 resamples)
  07_repeated_runs.csv        one row per run: 11 training seeds (fixed split) + 5 split seeds  (Editor 3)
  08_rule_ablation.txt        does removing Q-learning change any threshold-rule output?        (Editor 4)
  summary.txt                 paste-ready sentences for the manuscript and response letter
  versions.txt                Python and library versions

Usage:
  python revision_analysis.py --csv "agriculture_dataset(4).csv"
  python revision_analysis.py --csv data.csv --train-seeds 0 1 2 3 4 5 6 7 8 9 --split-seeds 1 2 3 4 5
  add --baselines-all-splits to also refit the supervised baselines for every split seed.
Runtime: roughly 30-90 min on a laptop for the default settings (Q-learning is pure Python).
"""
import argparse
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ---------------- configuration (identical to the released notebook) ----------------
CSI_WEIGHTS = {"M": 0.50, "C": 0.30, "P": 0.20}
PH_OPTIMUM_RANGES = {"Wheat": (6.0, 7.5), "Maize": (6.0, 7.5), "Rice": (4.0, 6.0)}
REQUIRED = ["Soil_Moisture", "Chlorophyll_Content", "Soil_pH", "NDVI",
            "Temperature", "Humidity", "Rainfall", "Crop_Health_Label"]
STATE_FEATURES = ["NDVI", "Soil_Moisture", "Soil_pH", "Temperature", "Humidity", "Rainfall"]
ACTIONS = np.array([0, 1, 2], dtype=int)
ALPHA, GAMMA, EPSILON, EPISODES = 0.10, 0.90, 0.20, 100
K_NEIGHBOURS, MAX_TRANSITIONS = 20, 20000
PRIMARY_SEED = 42
N_BOOT = 1000
PAPER = {"q_test_mae": 0.165142, "persist_test_mae": 0.162626, "q_val_mae": 0.164701,
         "persist_val_mae": 0.162280}
PAPER_TABLE7 = {"HistGradientBoosting": 0.123007, "ExtraTrees (80 trees)": 0.123856,
                "Decision Tree (depth 5)": 0.127409, "Random Forest (80 trees)": 0.127441,
                "Dummy mean": 1.192152}


# ---------------- data and pipeline ----------------
def load(csv):
    df = pd.read_csv(csv)
    work = df.copy()
    for col in REQUIRED:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work["Crop_Type"] = work["Crop_Type"].astype(str)
    work = work.dropna(subset=REQUIRED + ["Crop_Type"]).reset_index(drop=True)
    return work


def ph_deviation(frame):
    b = frame["Crop_Type"].map(PH_OPTIMUM_RANGES)
    lo = b.map(lambda t: t[0]).astype(float).to_numpy()
    hi = b.map(lambda t: t[1]).astype(float).to_numpy()
    ph = frame["Soil_pH"].to_numpy(float)
    return np.maximum(lo - ph, 0.0) + np.maximum(ph - hi, 0.0)


def prepare(work, split_seed):
    """Everything is fitted on the training partition only (as in the notebook)."""
    tr, tmp = train_test_split(work, test_size=0.30, random_state=split_seed,
                               stratify=work["Crop_Health_Label"])
    va, te = train_test_split(tmp, test_size=0.50, random_state=split_seed,
                              stratify=tmp["Crop_Health_Label"])
    tr, va, te = (f.copy().reset_index(drop=True) for f in (tr, va, te))

    m_min, m_max = tr["Soil_Moisture"].min(), tr["Soil_Moisture"].max()
    c_min, c_max = tr["Chlorophyll_Content"].min(), tr["Chlorophyll_Content"].max()
    p_scale = float(np.max(ph_deviation(tr)))

    def csi(f):
        m = 1 - ((f["Soil_Moisture"] - m_min) / (m_max - m_min)).clip(0, 1)
        c = 1 - ((f["Chlorophyll_Content"] - c_min) / (c_max - c_min)).clip(0, 1)
        p = np.clip(ph_deviation(f) / p_scale, 0, 1)
        return (CSI_WEIGHTS["M"] * m + CSI_WEIGHTS["C"] * c + CSI_WEIGHTS["P"] * p).to_numpy()

    for f in (tr, va, te):
        f["CSI"] = csi(f)
    cuts = np.quantile(tr["CSI"], [0.2, 0.4, 0.6, 0.8]).astype(float)
    for f in (tr, va, te):
        f["Stress_Level"] = np.searchsorted(cuts, f["CSI"].to_numpy(), side="right").astype(int)

    scaler = StandardScaler().fit(tr[STATE_FEATURES])
    xtr = scaler.transform(tr[STATE_FEATURES])
    xva = scaler.transform(va[STATE_FEATURES])
    xte = scaler.transform(te[STATE_FEATURES])
    bins = [np.unique(np.quantile(xtr[:, j], [1 / 3, 2 / 3])) for j in range(len(STATE_FEATURES))]

    def encode(levels, scaled):
        cols = np.column_stack([np.searchsorted(bins[j], scaled[:, j], side="right")
                                for j in range(len(STATE_FEATURES))])
        return [(int(levels[i]),) + tuple(int(v) for v in cols[i]) for i in range(len(levels))]

    lv_tr = tr["Stress_Level"].to_numpy(int)
    lv_va = va["Stress_Level"].to_numpy(int)
    lv_te = te["Stress_Level"].to_numpy(int)
    s_tr, s_va, s_te = encode(lv_tr, xtr), encode(lv_va, xva), encode(lv_te, xte)

    # 21 neighbours retrieved; training sources skip their own row index (self-exclusion)
    nn = NearestNeighbors(n_neighbors=min(K_NEIGHBOURS + 1, len(tr)), metric="euclidean",
                          n_jobs=-1).fit(xtr)

    def targets(levels, scaled, exclude=None):
        _, nbrs = nn.kneighbors(scaled)
        tgt = levels.copy()
        nxt_idx = np.full(len(levels), -1)
        fallback = np.zeros(len(levels), bool)
        for i, row in enumerate(nbrs):
            s = levels[i]
            for j in row:
                if exclude is not None and j == exclude[i]:
                    continue
                if s <= lv_tr[j] <= min(4, s + 2):
                    tgt[i], nxt_idx[i] = lv_tr[j], j
                    break
            else:
                fallback[i] = True
        first = nbrs[:, 0] if exclude is None else np.where(nbrs[:, 0] == exclude, nbrs[:, 1], nbrs[:, 0])
        return tgt, nxt_idx, fallback, lv_tr[first]

    rng = np.random.default_rng(split_seed)
    src = (np.sort(rng.choice(len(tr), MAX_TRANSITIONS, replace=False))
           if len(tr) > MAX_TRANSITIONS else np.arange(len(tr)))

    def bundle(levels, states, scaled, exclude=None):
        tgt, nxt_idx, fb, nearest_cls = targets(levels, scaled, exclude)
        nxt_states = [states[i] if nxt_idx[i] < 0 else s_tr[nxt_idx[i]] for i in range(len(levels))]
        return dict(cur=levels, tgt=tgt, states=states, next_states=nxt_states, fallback=fb,
                    nearest_cls=nearest_cls, X=np.column_stack([levels, scaled]))

    P = dict(
        train=bundle(lv_tr[src], [s_tr[i] for i in src], xtr[src], exclude=src),
        val=bundle(lv_va, s_va, xva),
        test=bundle(lv_te, s_te, xte),
        cuts=cuts, test_df=te, sizes=(len(tr), len(va), len(te)))
    P["_all_train"] = lambda: bundle(lv_tr, s_tr, xtr, exclude=np.arange(len(tr)))
    return P


def train_q(B, seed):
    rng = np.random.default_rng(seed)
    Q = defaultdict(lambda: np.zeros(len(ACTIONS)))
    updated = set()
    returns = []
    trans = list(zip(B["states"], B["cur"], B["tgt"], B["next_states"]))
    for _ in range(EPISODES):
        total = 0.0
        for k in rng.permutation(len(trans)):
            state, cur, target, nxt = trans[int(k)]
            a = int(rng.integers(len(ACTIONS))) if rng.random() < EPSILON else int(np.argmax(Q[state]))
            r = -float(abs(min(4, cur + int(ACTIONS[a])) - target))
            Q[state][a] += ALPHA * (r + GAMMA * float(np.max(Q[nxt])) - Q[state][a])
            updated.add(state)
            total += r
        returns.append(total)
    return Q, updated, np.asarray(returns)


def q_predict(Q, B):
    """Greedy action; numpy.argmax gives action 0 for unseen (all-zero) states.
    Reads Q without inserting new keys, unlike indexing the defaultdict."""
    zero = np.zeros(len(ACTIONS))
    a = np.array([int(np.argmax(Q.get(s, zero))) for s in B["states"]])
    return np.minimum(4, B["cur"] + ACTIONS[a])


def metrics(y, p):
    e = np.abs(np.asarray(y) - np.asarray(p))
    return dict(MAE=e.mean(), RMSE=np.sqrt((e ** 2).mean()), exact=100 * (e == 0).mean(),
                within1=100 * (e <= 1).mean())


def to_class(pred):
    return np.clip(np.rint(pred), 0, 4).astype(int)


def baselines(Btrain, Btest):
    models = {
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=PRIMARY_SEED),
        "ExtraTrees (80 trees)": ExtraTreesRegressor(n_estimators=80, random_state=PRIMARY_SEED, n_jobs=-1),
        "Decision Tree (depth 5)": DecisionTreeRegressor(max_depth=5, random_state=PRIMARY_SEED),
        "Random Forest (80 trees)": RandomForestRegressor(n_estimators=80, random_state=PRIMARY_SEED, n_jobs=-1),
        "Dummy mean": DummyRegressor(strategy="mean"),
    }
    out = {}
    for name, m in models.items():
        m.fit(Btrain["X"], Btrain["tgt"])
        out[name] = to_class(m.predict(Btest["X"]))
    return out


# ---------------- threshold rule (copied from notebook Step 6) ----------------
def rule(soil_moisture, predicted_stress, n_low=False, k_low=False, ph_stress=False):
    moisture_low = soil_moisture < 30.0
    constraints = int(moisture_low) + int(n_low) + int(k_low) + int(ph_stress)
    if predicted_stress is not None and int(predicted_stress) >= 4 and constraints >= 2:
        return "Crop Switching"
    if moisture_low:
        return "Irrigation"
    return "No Action"


def msd(x):
    x = np.asarray(x, float)
    return f"{x.mean():.6f} ± {x.std(ddof=1):.6f}" if len(x) > 1 else f"{x[0]:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--split-seeds", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("--baselines-all-splits", action="store_true")
    ap.add_argument("--out", default="revision_outputs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "versions.txt").write_text(
        f"Python {platform.python_version()}\nNumPy {np.__version__}\npandas {pd.__version__}\n"
        f"scikit-learn {sklearn.__version__}\n")
    S = []  # summary lines

    work = load(a.csv)
    print("Preparing primary split (seed 42) ...", flush=True)
    P = prepare(work, PRIMARY_SEED)
    Q, updated, ret = train_q(P["train"], PRIMARY_SEED)
    n_entries = len(Q)
    pred = {k: q_predict(Q, P[k]) for k in ("val", "test")}
    mq = {k: metrics(P[k]["tgt"], pred[k]) for k in ("val", "test")}
    mp = {k: metrics(P[k]["tgt"], P[k]["cur"]) for k in ("val", "test")}

    # 01 primary check
    chk = (f"Primary run (split 42, Q seed 42)\n"
           f"  Q-table entries: {n_entries} (paper 2,029); updated source states: {len(updated)}\n"
           f"  final-10 mean return: {ret[-10:].mean():.1f} (paper -5,095.3)\n"
           f"  val  MAE Q {mq['val']['MAE']:.6f} (paper {PAPER['q_val_mae']}) | persistence {mp['val']['MAE']:.6f} (paper {PAPER['persist_val_mae']})\n"
           f"  test MAE Q {mq['test']['MAE']:.6f} (paper {PAPER['q_test_mae']}) | persistence {mp['test']['MAE']:.6f} (paper {PAPER['persist_test_mae']})\n")
    ok = abs(mq["test"]["MAE"] - PAPER["q_test_mae"]) < 5e-6 and abs(mp["test"]["MAE"] - PAPER["persist_test_mae"]) < 5e-6
    chk += "  MATCHES PAPER\n" if ok else "  DOES NOT MATCH PAPER: check CSV file and library versions before using any number.\n"
    (out / "01_primary_check.txt").write_text(chk)
    print(chk, flush=True)

    # 02 composition
    rows = []
    for k, label in (("train", "training (20,000 sources)"), ("val", "validation"), ("test", "test")):
        d = P[k]["tgt"] - P[k]["cur"]
        n = len(d)
        rows.append(dict(partition=label, n=n,
                         unchanged=int((d == 0).sum()), plus1=int((d == 1).sum()), plus2=int((d == 2).sum()),
                         unchanged_pct=100 * (d == 0).mean(), plus1_pct=100 * (d == 1).mean(),
                         plus2_pct=100 * (d == 2).mean(),
                         class4_sources=int((P[k]["cur"] == 4).sum()),
                         class4_pct=100 * (P[k]["cur"] == 4).mean()))
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "02_target_composition.csv", index=False)
    for r in rows:
        S.append(f"[Composition] {r['partition']}: unchanged {r['unchanged']:,} ({r['unchanged_pct']:.2f}%), "
                 f"+1 {r['plus1']:,} ({r['plus1_pct']:.2f}%), +2 {r['plus2']:,} ({r['plus2_pct']:.2f}%); "
                 f"class-4 sources {r['class4_pct']:.2f}%")

    # 03 unrestricted nearest neighbour
    rows = []
    for k in ("train", "val", "test"):
        diff = P[k]["nearest_cls"] - P[k]["cur"]
        rows.append(dict(partition=k, lower_pct=100 * (diff < 0).mean(), same_pct=100 * (diff == 0).mean(),
                         higher_pct=100 * (diff > 0).mean()))
    pd.DataFrame(rows).to_csv(out / "03_unrestricted_nn.csv", index=False)
    t = rows[2]
    S.append(f"[Unrestricted NN, test] nearest neighbour lower class {t['lower_pct']:.2f}%, same {t['same_pct']:.2f}%, "
             f"higher {t['higher_pct']:.2f}%")

    # 04 fallback and unseen states
    rows = []
    for k in ("train", "val", "test"):
        st = P[k]["states"]
        not_updated = np.array([s not in updated for s in st])
        rows.append(dict(partition=k, n=len(st), fallback=int(P[k]["fallback"].sum()),
                         fallback_pct=100 * P[k]["fallback"].mean(),
                         unseen_or_never_updated=int(not_updated.sum()),
                         unseen_pct=100 * not_updated.mean()))
    pd.DataFrame(rows).to_csv(out / "04_fallback_and_unseen.csv", index=False)
    for r in rows:
        S.append(f"[Fallback/unseen] {r['partition']}: self-transition fallback {r['fallback']:,} ({r['fallback_pct']:.3f}%); "
                 f"states never updated in training (-> action 0 = persistence) {r['unseen_or_never_updated']:,} ({r['unseen_pct']:.2f}%)")

    # 05 Table 7 under both baseline training sets
    print("Fitting baselines (A: 20,000 sources; B: all training records) ...", flush=True)
    t7 = []
    variants = {"A_20000_sources": P["train"], "B_all_training": P["_all_train"]()}
    preds_by_variant = {}
    for vname, Btr in variants.items():
        preds = baselines(Btr, P["test"])
        preds_by_variant[vname] = preds
        for name, p in preds.items():
            m = metrics(P["test"]["tgt"], p)
            t7.append(dict(variant=vname, model=name, **m,
                           paper_MAE=PAPER_TABLE7.get(name), abs_diff=abs(m["MAE"] - PAPER_TABLE7[name])))
    for name, p in (("Persistence (current class)", P["test"]["cur"]), ("Tabular Q-learning", pred["test"])):
        t7.append(dict(variant="both", model=name, **metrics(P["test"]["tgt"], p)))
    t7 = pd.DataFrame(t7)
    t7.to_csv(out / "05_table7_reproduction.csv", index=False)
    err = t7.dropna(subset=["abs_diff"]).groupby("variant")["abs_diff"].max()
    best = err.idxmin()
    S.append(f"[Table 7] baseline training set that reproduces Table 7: {best} (max |MAE diff| {err[best]:.6f}; "
             f"other variant {err.drop(best).iloc[0]:.6f}). If neither is ~0, baseline settings differ from this script.")

    # 06 paired bootstrap (same resampled records for both models)
    rng = np.random.default_rng(PRIMARY_SEED)
    y = P["test"]["tgt"]
    eq = np.abs(y - pred["test"])
    comps = {"Persistence": P["test"]["cur"], **{k: v for k, v in preds_by_variant[best].items()
                                                 if k in ("HistGradientBoosting", "ExtraTrees (80 trees)")}}
    idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    rows = []
    for name, p in comps.items():
        diff = np.abs(y - p) - eq
        boots = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(dict(model=name, mean_diff=diff.mean(), ci_low=lo, ci_high=hi))
        S.append(f"[Bootstrap] {name} minus Q-learning: {diff.mean():.6f} (95% CI {lo:.6f} to {hi:.6f})")
    pd.DataFrame(rows).to_csv(out / "06_bootstrap.csv", index=False)

    # 07 repeated runs
    runs = [dict(mode="primary", split_seed=PRIMARY_SEED, q_seed=PRIMARY_SEED, q_mae=mq["test"]["MAE"],
                 persist_mae=mp["test"]["MAE"], q_exact=mq["test"]["exact"], persist_exact=mp["test"]["exact"],
                 q_entries=n_entries)]
    for s in [s for s in a.train_seeds if s != PRIMARY_SEED]:
        print(f"Training seed {s} ...", flush=True)
        Qs, _, _ = train_q(P["train"], s)
        m = metrics(y, q_predict(Qs, P["test"]))
        runs.append(dict(mode="train_seed", split_seed=PRIMARY_SEED, q_seed=s, q_mae=m["MAE"],
                         persist_mae=mp["test"]["MAE"], q_exact=m["exact"], persist_exact=mp["test"]["exact"],
                         q_entries=len(Qs)))
    for s in a.split_seeds:
        print(f"Split seed {s} (full pipeline) ...", flush=True)
        Ps = prepare(work, s)
        Qs, _, _ = train_q(Ps["train"], s)
        m = metrics(Ps["test"]["tgt"], q_predict(Qs, Ps["test"]))
        p_ = metrics(Ps["test"]["tgt"], Ps["test"]["cur"])
        row = dict(mode="split_seed", split_seed=s, q_seed=s, q_mae=m["MAE"], persist_mae=p_["MAE"],
                   q_exact=m["exact"], persist_exact=p_["exact"], q_entries=len(Qs))
        if a.baselines_all_splits:
            Btr = Ps["train"] if best.startswith("A") else Ps["_all_train"]()
            hgb = baselines(Btr, Ps["test"])["HistGradientBoosting"]
            row["hgb_mae"] = metrics(Ps["test"]["tgt"], hgb)["MAE"]
        runs.append(row)
    R = pd.DataFrame(runs)
    R["q_worse_than_persistence"] = R.q_mae > R.persist_mae
    R.to_csv(out / "07_repeated_runs.csv", index=False)
    A = R[R["mode"].isin(["primary", "train_seed"])]
    B = R[R["mode"] == "split_seed"]
    S.append(f"[Seeds, fixed split] n = {len(A)} runs; Q-learning test MAE {msd(A.q_mae)} (range {A.q_mae.min():.6f}-{A.q_mae.max():.6f}); "
             f"exact agreement {msd(A.q_exact)}%; persistence {mp['test']['MAE']:.6f}; Q worse than persistence in {int(A.q_worse_than_persistence.sum())}/{len(A)} runs")
    if len(B):
        S.append(f"[Seeds, full pipeline] n = {len(B)} runs; Q-learning test MAE {msd(B.q_mae)}; persistence {msd(B.persist_mae)}; "
                 f"Q worse than persistence in {int(B.q_worse_than_persistence.sum())}/{len(B)} runs")
    S.append(f"[Seeds, all] Q worse than persistence in {int(R.q_worse_than_persistence.sum())}/{len(R)} runs")

    # 08 threshold-rule ablation on the test partition
    sm = P["test_df"]["Soil_Moisture"].to_numpy(float)
    with_q = [rule(sm[i], pred["test"][i]) for i in range(len(sm))]
    without_q = [rule(sm[i], None) for i in range(len(sm))]
    worst_case = [rule(sm[i], 4) for i in range(len(sm))]   # every record forced to estimated class 4
    changed = sum(x != z for x, z in zip(with_q, without_q))
    changed_w = sum(x != z for x, z in zip(with_q, worst_case))
    counts = pd.Series(with_q).value_counts().to_dict()
    txt = (f"Threshold-rule ablation (test, n = {len(sm)}):\n  outputs with Q-learning estimate: {counts}\n"
           f"  outputs changed when the Q-learning estimate is removed: {changed}\n"
           f"  outputs changed even if every estimate is set to class 4: {changed_w}\n")
    (out / "08_rule_ablation.txt").write_text(txt)
    S.append(f"[Ablation] outputs {counts}; changed when Q-learning removed: {changed}; changed if all estimates = 4: {changed_w}")

    (out / "summary.txt").write_text(chk + "\n" + "\n".join(S) + "\n")
    print("\n" + "\n".join(S))


if __name__ == "__main__":
    sys.exit(main())
