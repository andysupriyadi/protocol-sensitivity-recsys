#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-checks the numbers reported in the manuscript against the pipeline outputs.

Run AFTER run_recommendation_models.py and split_protocol_sensitivity.py. The script reads
model_results/all_results.csv and model_results/split_protocol/*.csv, recomputes every
summary figure quoted in the text, and writes:

    model_results/split_protocol/verification_report.md   (claim vs. pipeline, OK/CHECK)
    model_results/split_protocol/table4_kendall_tau.csv    (Kendall's tau as a file, Table 4)

A "CHECK" flag means the manuscript text and the pipeline output disagree beyond rounding,
so the text (or the run) should be revisited before submission.

If you revise a number in the manuscript, update CLAIMS below accordingly.

Author:  Andy Supriyadi (andy.supriyadi@staff.uns.ac.id)
License: MIT
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
RES_DIR = PROJECT_DIR / "model_results"
SP_DIR = RES_DIR / "split_protocol"

PROTOCOLS = ["random_loo", "user_temporal", "global_temporal"]
BASELINES = {"Random", "MostPopular"}

# Numbers as stated in the manuscript: (low, high) ranges or single values.
# Percentages are in percent; metric values are on their natural scale.
CLAIMS = {
    "leak_random_local_pct":     (87, 89),    # Sec. 3.3
    "leak_random_global_pct":    (82, 84),    # Sec. 3.3
    "leak_usertemp_global_pct":  (58, 59),    # Sec. 3.3
    "excluded_globaltemp_pct":   (17, 18),    # Sec. 3.3 / 6
    "mae_rise_random_pct":       (15, 21),    # Abstract (constant-prediction baseline)
    "ndcg_inflation_pers_pct":   (20, 79),    # Sec. 4.4 (+20% 2-cat ... +79% 4-cat)
    "ndcg_inflation_random_pct": 2,           # Sec. 4.4 (~2%)
    "kendall_tau":               (0.85, 1.00),# Abstract / Sec. 4.5
    "reversals_uniform":         0,           # Sec. 4.5
    "reversals_samecat":         0,           # Sec. 4.5
    "tie_gap_max":               0.81,        # Abstract / Sec. 4.8
    "tie_rate_cf_pct":           (87, 95),    # Sec. 3.6 / 4.6
    "cbf_catalog_uniform":       0.585,       # Abstract
    "cbf_catalog_samecat":       0.264,       # Abstract
}

TOL_PCT = 1.0     # tolerance for percentages (percentage points)
TOL_VAL = 0.006   # tolerance for metric values (covers 3-decimal rounding)

rows = []          # report rows: (item, manuscript, pipeline, status, note)


def _status(claim, got, tol):
    """Compare a claim (single value or (lo, hi)) with a computed value or (lo, hi)."""
    if got is None or (isinstance(got, float) and np.isnan(got)):
        return "MISSING"
    if isinstance(claim, tuple):
        lo_ok = abs(claim[0] - got[0]) <= tol
        hi_ok = abs(claim[1] - got[1]) <= tol
        return "OK" if (lo_ok and hi_ok) else "CHECK"
    return "OK" if abs(claim - got) <= tol else "CHECK"


def _fmt(x, pct=False):
    if x is None:
        return "n/a"
    f = (lambda v: f"{v:.1f}%") if pct else (lambda v: f"{v:.3f}")
    return f"{f(x[0])} - {f(x[1])}" if isinstance(x, tuple) else f(x)


def add(item, key, got, pct, note=""):
    claim = CLAIMS[key]
    tol = TOL_PCT if pct else TOL_VAL
    rows.append((item, _fmt(claim, pct), _fmt(got, pct), _status(claim, got, tol), note))


def rng(series):
    s = pd.Series(series).dropna()
    return (float(s.min()), float(s.max())) if len(s) else None


def load(path):
    if not path.exists():
        print(f"[!] Not found: {path}")
        return None
    return pd.read_csv(path)


def main():
    leak = load(SP_DIR / "leakage_diagnostics.csv")
    comp = load(SP_DIR / "split_comparison.csv")
    try:
        revs = pd.read_csv(SP_DIR / "order_reversals.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        revs = pd.DataFrame(columns=["neg_scheme"])   # no reversals recorded
    allr = load(RES_DIR / "all_results.csv")
    if leak is None or comp is None or allr is None:
        print("Run run_recommendation_models.py and split_protocol_sensitivity.py first.")
        return

    # ---------------- 1) leakage diagnostics (Table 1, Sec. 3.3)
    loc = "frac_test_with_later_TRAIN_interaction_of_same_user"
    glo = "frac_test_item_with_later_TRAIN_interaction_by_others"
    rl = leak[leak.protocol == "random_loo"]
    ut = leak[leak.protocol == "user_temporal"]
    add("random_loo: local-timeline leakage", "leak_random_local_pct", rng(rl[loc] * 100), True)
    add("random_loo: global-timeline leakage", "leak_random_global_pct", rng(rl[glo] * 100), True)
    add("user_temporal: global-timeline leakage", "leak_usertemp_global_pct", rng(ut[glo] * 100), True)

    # share of global_temporal test instances that cannot be evaluated (user/item unseen in train)
    gt_n = leak[leak.protocol == "global_temporal"].set_index("scenario")["n_test"]
    gt_eval = (comp[(comp.protocol == "global_temporal") & (comp.neg_scheme == "uniform")]
               .groupby("scenario")["n_evaluated"].first())
    excl = ((1 - gt_eval / gt_n) * 100).dropna()
    add("global_temporal: excluded test instances", "excluded_globaltemp_pct", rng(excl), True,
        "share of post-cutoff test instances dropped (user/item unseen in train)")

    # ---------------- 2) MAE shift random_loo -> global_temporal (Table 2, Abstract)
    u = comp[(comp.neg_scheme == "uniform") & comp.MAE.notna()]
    mae_rand, mae_all = {}, []
    for sc, g in u.groupby("scenario"):
        p = g.pivot(index="model", columns="protocol", values="MAE")
        if {"random_loo", "global_temporal"} <= set(p.columns):
            rise = (p["global_temporal"] - p["random_loo"]) / p["random_loo"] * 100
            mae_all.append(rise.rename(sc))
            if "Random" in rise.index:
                mae_rand[sc] = rise["Random"]
    add("MAE rise, Random baseline (both scenarios)", "mae_rise_random_pct", rng(mae_rand.values()), True,
        "per scenario: " + ", ".join(f"{k}={v:.1f}%" for k, v in mae_rand.items()))
    if mae_all:
        allrise = pd.concat(mae_all, axis=1)
        print("\nMAE rise random_loo -> global_temporal (%), per model and scenario:")
        print(allrise.round(1).to_string())
        allrise.round(2).to_csv(SP_DIR / "mae_rise_by_model.csv")

    # ---------------- 3) NDCG@10 inflation global_temporal -> random_loo (Table 3, Sec. 4.4)
    infl_pers, infl_rand = [], []
    for sc, g in comp[comp.neg_scheme == "uniform"].groupby("scenario"):
        p = g.pivot(index="model", columns="protocol", values="NDCG@10")
        if {"random_loo", "global_temporal"} <= set(p.columns):
            inf = (p["random_loo"] - p["global_temporal"]) / p["global_temporal"] * 100
            infl_pers.extend(inf.drop(labels=list(BASELINES & set(inf.index))).tolist())
            if "Random" in inf.index:
                infl_rand.append(abs(inf["Random"]))
    add("NDCG@10 inflation, personalized models", "ndcg_inflation_pers_pct", rng(infl_pers), True)
    add("NDCG@10 change, Random baseline (max |%|)", "ndcg_inflation_random_pct",
        max(infl_rand) if infl_rand else None, True)

    # ---------------- 4) Kendall's tau (Table 4) -> saved as a file
    taus = []
    for (sc, scheme), g in comp.groupby(["scenario", "neg_scheme"]):
        piv = g.pivot(index="model", columns="protocol", values="NDCG@10")
        for a, b in combinations([p for p in PROTOCOLS if p in piv.columns], 2):
            common = piv[[a, b]].dropna()
            tau, pval = kendalltau(common[a], common[b])
            taus.append({"scenario": sc, "neg_scheme": scheme, "protocol_A": a, "protocol_B": b,
                         "kendall_tau": round(float(tau), 3), "p_value": round(float(pval), 4),
                         "n_models": len(common)})
    tdf = pd.DataFrame(taus)
    tdf.to_csv(SP_DIR / "table4_kendall_tau.csv", index=False)
    add("Kendall's tau across protocol pairs", "kendall_tau", rng(tdf.kendall_tau), False,
        f"{len(tdf)} protocol-pair comparisons")

    # ---------------- 5) significant rank reversals (Sec. 4.5)
    n_models = comp.model.nunique()
    n_pairs = n_models * (n_models - 1) // 2
    n_scen = comp.scenario.nunique()
    for scheme, key in (("uniform", "reversals_uniform"), ("samecat", "reversals_samecat")):
        n = int((revs.neg_scheme == scheme).sum()) if len(revs) else 0
        add(f"significant rank reversals ({scheme})", key, float(n), False,
            f"examined: {n_pairs} model pairs x 3 protocol pairs x {n_scen} scenarios = {n_pairs*3*n_scen}")

    # ---------------- 6) tie handling (Table 5, user_temporal, uniform, 4-category)
    t = allr[(allr.neg_scheme == "uniform") & (allr.scenario == "scenario_4cat")].set_index("model")
    if len(t):
        gap = t["Recall@10_optimisticTies"] - t["Recall@10"]
        add("max optimistic-minus-fair Recall@10 gap", "tie_gap_max", float(gap.max()), False,
            f"largest for {gap.idxmax()}")
        cf = [m for m in ("CF_User", "Item_KNN") if m in t.index]
        tr_all = allr[(allr.neg_scheme == "uniform") & allr.model.isin(cf)]["tie_rate"] * 100
        add("tie rate, CF_User / Item_KNN (all scenarios)", "tie_rate_cf_pct", rng(tr_all), True)

    # ---------------- 7) negative-sampling composition (Table 6)
    nc = allr[allr.model.isin(["CBF_catalog", "MostPopular"]) & allr.neg_scheme.isin(["uniform", "samecat"])]
    piv = nc.pivot_table(index=["scenario", "neg_scheme"], columns="model", values="Recall@10")
    if "CBF_catalog" in piv.columns:
        piv["advantage"] = piv["CBF_catalog"] - piv.get("MostPopular", np.nan)
        print("\nCBF_catalog vs MostPopular, Recall@10 (Table 6):")
        print(piv.round(3).to_string())
        if ("scenario_4cat", "uniform") in piv.index:
            add("CBF_catalog Recall@10, uniform (4-cat)", "cbf_catalog_uniform",
                float(piv.loc[("scenario_4cat", "uniform"), "CBF_catalog"]), False)
        if ("scenario_4cat", "samecat") in piv.index:
            add("CBF_catalog Recall@10, samecat (4-cat)", "cbf_catalog_samecat",
                float(piv.loc[("scenario_4cat", "samecat"), "CBF_catalog"]), False)

    # ---------------- report
    lines = ["# Manuscript vs. pipeline verification", "",
             "| Item | Manuscript | Pipeline | Status | Note |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | **{d}** | {e} |" for a, b, c, d, e in rows]
    n_check = sum(r[3] != "OK" for r in rows)
    lines += ["", f"**{len(rows) - n_check} OK, {n_check} to check.**"]
    (SP_DIR / "verification_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"{'Item':48s} {'Manuscript':18s} {'Pipeline':18s} Status")
    print("=" * 100)
    for a, b, c, d, _ in rows:
        print(f"{a:48s} {b:18s} {c:18s} {d}")
    print(f"\n{len(rows) - n_check} OK, {n_check} to check.")
    print(f"Report: {SP_DIR / 'verification_report.md'}")


if __name__ == "__main__":
    main()
