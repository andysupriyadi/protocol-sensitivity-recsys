#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Protocol-sensitivity analysis for offline recommendation evaluation.

Compares THREE train-test split protocols on the same data and the same model suite:
  (a) random_loo      - one RANDOM interaction per user is held out as the test instance
                        (the rest form the training set); violates the temporal order.
  (b) user_temporal   - each user's LAST interaction is held out (the main protocol of this
                        study; already materialized in scenarios/*.csv); item-level leakage
                        remains, since other users' interactions occurring after the test
                        timestamp are still present in the training set.
  (c) global_temporal - train ONLY on interactions at or before a global cutoff timestamp
                        (the 0.8 quantile); the test instance is each user's FIRST interaction
                        after the cutoff; free of temporal leakage.

Leakage is quantified explicitly for every protocol. Results for (b) are reused from
model_results/all_results.csv when available (identical code and seed); otherwise the suite
is re-run for (b) as well.

HOW TO RUN (from the same folder as run_recommendation_models.py and scenarios/):
    python split_protocol_sensitivity.py
Estimated runtime: 40-60 minutes (2 scenarios x 2 new protocols). Edit SCENARIOS_TO_RUN to
run other scenarios.

Dependencies: this script orchestrates the split protocols; the model implementations,
evaluation, bootstrap, tie-handling, and negative-candidate construction live in
run_recommendation_models.py, imported below as `rrm`.

Author:  Andy Supriyadi (andy.supriyadi@staff.uns.ac.id)
License: MIT
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

try:
    import run_recommendation_models as rrm
except ImportError:
    import run_recommendation_models_v5 as rrm

SCRIPT_DIR = Path(__file__).resolve().parent
# Works both in the repository layout (scripts in src/, data folders at the project root)
# and in a flat layout (scripts and data folders side by side).
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
SCEN_DIR = PROJECT_DIR / "scenarios"
OUT_DIR = PROJECT_DIR / "model_results" / "split_protocol"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS_TO_RUN = ["scenario_2cat", "scenario_4cat"]
GLOBAL_CUT_QUANTILE = 0.8
SCHEMES = ("uniform", "samecat")
SEED = rrm.RANDOM_SEED
N_NEG = 99
MODELS = ["Random", "MostPopular", "CBF_text", "CBF_catalog", "CBF_both", "CF_User", "Item_KNN",
          "MF", "UserKNN_topN", "ItemKNN_topN", "BPR_MF"]
PROTOCOLS = ["random_loo", "user_temporal", "global_temporal"]

# ---------------------------------------------------------------- splits & negatives
def random_loo_split(full_df, seed=SEED):
    cnt = full_df.groupby("user_id")["parent_asin"].transform("count")
    elig = full_df[cnt >= 2]
    idx = elig.groupby("user_id").sample(n=1, random_state=seed).index
    return full_df.drop(idx), full_df.loc[idx].copy()


def global_temporal_split(full_df, q=GLOBAL_CUT_QUANTILE):
    t = full_df["timestamp"].quantile(q)
    train = full_df[full_df["timestamp"] <= t].copy()
    after = full_df[full_df["timestamp"] > t].sort_values("timestamp")
    test = after.groupby("user_id").head(1)
    test = test[test["user_id"].isin(set(train["user_id"]))].copy()
    return train, test, t


def attach_uniform_negatives(test_df, full_df, maps, n_neg=N_NEG, seed=SEED):
    """99 uniform-random negatives from the training catalog, excluding any item the user has
    ever consumed (across all time)."""
    rng = np.random.default_rng(seed)
    hist = {}
    for u, it in zip(full_df["user_id"].values, full_df["parent_asin"].values):
        if u in maps.user2idx and it in maps.item2idx:
            hist.setdefault(maps.user2idx[u], set()).add(maps.item2idx[it])
    out = []
    for u in test_df["user_id"].values:
        h = hist.get(maps.user2idx.get(u, -1), set())
        chosen, seen = [], set()
        while len(chosen) < n_neg:
            for d in rng.integers(0, maps.n_items, size=300):
                d = int(d)
                if d in h or d in seen:
                    continue
                seen.add(d); chosen.append(d)
                if len(chosen) == n_neg:
                    break
        out.append(",".join(maps.idx2item[j] for j in chosen))
    test_df = test_df.copy()
    test_df["negative_samples"] = out
    return test_df


def leakage_diagnostics(scenario, protocol, train_df, test_df):
    item_max = train_df.groupby("parent_asin")["timestamp"].max()
    user_max = train_df.groupby("user_id")["timestamp"].max()
    t_item = test_df["parent_asin"].map(item_max)
    t_user = test_df["user_id"].map(user_max)
    return {"scenario": scenario, "protocol": protocol, "n_train": len(train_df), "n_test": len(test_df),
            "frac_test_with_later_TRAIN_interaction_of_same_user": float((t_user > test_df["timestamp"]).mean()),
            "frac_test_item_with_later_TRAIN_interaction_by_others": float((t_item > test_df["timestamp"]).mean())}

# ---------------------------------------------------------------- model suite
def run_suite(scenario, protocol, train_df, test_df, full_df):
    t0 = time.time()
    maps = rrm.IndexMaps(train_df["user_id"], train_df["parent_asin"])
    rm = rrm.build_rating_matrix(train_df, maps)
    test_df = test_df if "negative_samples" in test_df.columns else attach_uniform_negatives(test_df, full_df, maps)
    inst = {"uniform": rrm.prepare_instances(test_df, maps)}
    inst["samecat"] = rrm.build_samecat_instances(inst["uniform"], train_df, full_df, maps)
    n_drop = len(test_df) - len(inst["uniform"])
    print(f"  [{protocol}] train={len(train_df):,} test_eval={len(inst['uniform']):,} "
          f"(dropped because user/item absent from train: {n_drop:,})")
    gm = train_df["rating"].mean()

    fitted = {}
    rnd = rrm.RandomBaseline().fit(train_df); fitted["Random"] = (rnd.score, rnd.predict_rating)
    pop = rrm.MostPopularBaseline().fit(rm); fitted["MostPopular"] = (pop.score, pop.predict_rating)
    for src in ("text", "catalog", "both"):
        c = rrm.CBFModel(source=src).fit(train_df, maps)
        fitted[f"CBF_{src}"] = (c.score, (lambda cc: (lambda u, i: cc.predict_rating(u, i, gm)))(c))
    ucf = rrm.KNNModel(based_on="user").fit(rm); fitted["CF_User"] = (ucf.score, ucf.predict_rating)
    icf = rrm.KNNModel(based_on="item").fit(rm); fitted["Item_KNN"] = (icf.score, icf.predict_rating)
    mf = rrm.MFModel().fit(train_df, maps); fitted["MF"] = (mf.score, mf.predict_rating)
    fitted["UserKNN_topN"] = (rrm.TopNAdapter(ucf).score, None)
    fitted["ItemKNN_topN"] = (rrm.TopNAdapter(icf).score, None)
    bpr = rrm.BPRMF().fit(train_df, maps); fitted["BPR_MF"] = (bpr.score, None)

    summaries, per = [], {s: {} for s in SCHEMES}
    for name in MODELS:
        score_fn, pred_fn = fitted[name]
        for sc in SCHEMES:
            s, arr = rrm.evaluate_model(name, score_fn, pred_fn if sc == "uniform" else None, inst[sc])
            s.update({"scenario": scenario, "protocol": protocol, "neg_scheme": sc})
            summaries.append(s); per[sc][name] = arr
    for sc in SCHEMES:
        stats = rrm.bootstrap_all(per[sc])  # uses BOOTSTRAP_B = 2000 (consistent with the paper)
        for s in summaries:
            if s["neg_scheme"] != sc:
                continue
            for nm in rrm.STAT_NAMES:
                lo, hi = np.percentile(stats[s["model"]][nm], [2.5, 97.5])
                s[f"{nm}_CI_lo"], s[f"{nm}_CI_hi"] = float(lo), float(hi)
    print(f"      done ({(time.time()-t0)/60:.1f} min)")
    return summaries

# ---------------------------------------------------------------- analysis
def analyse(df):
    lines = []
    for (sc, scheme), g in df.groupby(["scenario", "neg_scheme"]):
        print("\n" + "=" * 118)
        print(f"{sc} | negatives={scheme} | Recall@10 [NDCG@10] per protocol")
        print("=" * 118)
        piv_r = g.pivot(index="model", columns="protocol", values="Recall@10")
        piv_n = g.pivot(index="model", columns="protocol", values="NDCG@10")
        prots = [p for p in PROTOCOLS if p in piv_r.columns]
        show = pd.DataFrame({p: [f"{piv_r.loc[m, p]:.3f} [{piv_n.loc[m, p]:.3f}]" for m in piv_r.index] for p in prots}, index=piv_r.index)
        print(show.loc[[m for m in MODELS if m in show.index]].to_string())
        for i in range(len(prots)):
            for j in range(i + 1, len(prots)):
                a, b = prots[i], prots[j]
                common = piv_n[[a, b]].dropna()
                tau, p = kendalltau(common[a], common[b])
                print(f"  Kendall's tau of NDCG@10 model ranking: {a} vs {b} = {tau:.2f} (p={p:.3f}, n_models={len(common)})")
        # significant rank reversals: 95% CI for NDCG@10 non-overlapping in BOTH protocols, opposite direction
        ci = g.set_index(["protocol", "model"])
        for i in range(len(prots)):
            for j in range(i + 1, len(prots)):
                a, b = prots[i], prots[j]
                flips = []
                for x in range(len(MODELS)):
                    for y in range(x + 1, len(MODELS)):
                        m1, m2 = MODELS[x], MODELS[y]
                        def d(p_):
                            lo1, hi1 = ci.loc[(p_, m1), ["NDCG@10_CI_lo", "NDCG@10_CI_hi"]]
                            lo2, hi2 = ci.loc[(p_, m2), ["NDCG@10_CI_lo", "NDCG@10_CI_hi"]]
                            return 1 if lo1 > hi2 else (-1 if hi1 < lo2 else 0)
                        try:
                            if d(a) * d(b) == -1:
                                flips.append((m1, m2))
                        except KeyError:
                            pass
                print(f"  Significant rank reversals {a} vs {b}: {len(flips)} of {len(MODELS)*(len(MODELS)-1)//2} model pairs")
                for m1, m2 in flips:
                    lines.append({"scenario": sc, "neg_scheme": scheme, "protocol_A": a, "protocol_B": b, "model_1": m1, "model_2": m2})
                    print(f"      {m1} vs {m2}")
    pd.DataFrame(lines, columns=["scenario", "neg_scheme", "protocol_A", "protocol_B", "model_1", "model_2"]
                 ).to_csv(OUT_DIR / "order_reversals.csv", index=False)

def main():
    cached_path = PROJECT_DIR / "model_results" / "all_results.csv"
    cached = pd.read_csv(cached_path) if cached_path.exists() else None
    rows, diag = [], []
    for scenario in SCENARIOS_TO_RUN:
        print("=" * 100); print(f"SCENARIO: {scenario}"); print("=" * 100)
        tr = pd.read_csv(SCEN_DIR / f"{scenario}_train.csv", low_memory=False)
        te = pd.read_csv(SCEN_DIR / f"{scenario}_test.csv", low_memory=False)
        full = pd.concat([tr, te.drop(columns=["negative_samples"])], ignore_index=True)

        # (b) user_temporal
        diag.append(leakage_diagnostics(scenario, "user_temporal", tr, te))
        if cached is not None:
            c = cached[(cached["scenario"] == scenario) & (cached["neg_scheme"].isin(SCHEMES)) & (cached["model"].isin(MODELS))].copy()
            c["protocol"] = "user_temporal"
            rows.extend(c.to_dict("records"))
            print("  [user_temporal] using cached results (model_results/all_results.csv)")
        else:
            rows.extend(run_suite(scenario, "user_temporal", tr, te, full))

        # (a) random_loo
        r_tr, r_te = random_loo_split(full)
        diag.append(leakage_diagnostics(scenario, "random_loo", r_tr, r_te))
        rows.extend(run_suite(scenario, "random_loo", r_tr, r_te, full))

        # (c) global_temporal
        g_tr, g_te, t_cut = global_temporal_split(full)
        print(f"  global cutoff (quantile {GLOBAL_CUT_QUANTILE}): {t_cut}")
        diag.append(leakage_diagnostics(scenario, "global_temporal", g_tr, g_te))
        rows.extend(run_suite(scenario, "global_temporal", g_tr, g_te, full))

    df = pd.DataFrame(rows)
    keep = ["scenario", "protocol", "neg_scheme", "model", "MAE", "RMSE", "Precision@10", "Recall@10", "NDCG@10",
            "n_evaluated"] + [c for c in df.columns if c.endswith("_CI_lo") or c.endswith("_CI_hi")]
    df = df[keep]
    df.to_csv(OUT_DIR / "split_comparison.csv", index=False)
    dg = pd.DataFrame(diag); dg.to_csv(OUT_DIR / "leakage_diagnostics.csv", index=False)
    print("\n" + "=" * 100); print("TEMPORAL LEAKAGE DIAGNOSTICS"); print("=" * 100)
    print(dg.round(3).to_string(index=False))
    analyse(df)
    print(f"\nSaved to {OUT_DIR}: split_comparison.csv, leakage_diagnostics.csv, order_reversals.csv")


if __name__ == "__main__":
    main()
