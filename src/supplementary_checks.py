#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Two supplementary checks quoted in Sections 4.3 and 4.5 of the article.

(a) Rating shift by protocol. For each protocol, the mean rating of the training set, the mean
    rating of the evaluated test instances, their difference, the share of five-star test
    ratings, and the MAE of the Random baseline (a constant prediction equal to the training
    mean). The MAE column reproduces the Random row of Table 2.
(b) Kendall's tau without the baselines. The NDCG@10 ranking agreement between protocols is
    recomputed on the nine personalized models only, since Random and MostPopular sit at fixed
    ends of every ranking.

Outputs, written to model_results/split_protocol/:
    rating_shift.csv, kendall_tau_personalized.csv

Run from the repository root after split_protocol_sensitivity.py:
    python src/supplementary_checks.py
"""
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
SCEN_DIR = PROJECT_DIR / "scenarios"
OUT_DIR = PROJECT_DIR / "model_results" / "split_protocol"
SEED, CUT_QUANTILE = 42, 0.8
BASELINES = ("Random", "MostPopular")
PAIRS = (("random_loo", "user_temporal"), ("random_loo", "global_temporal"),
         ("user_temporal", "global_temporal"))


def random_loo_split(full):
    """Same rule as split_protocol_sensitivity.py: one random interaction per user as test."""
    cnt = full.groupby("user_id")["parent_asin"].transform("count")
    idx = full[cnt >= 2].groupby("user_id").sample(n=1, random_state=SEED).index
    return full.drop(idx), full.loc[idx]


def global_temporal_split(full):
    """Same rule as split_protocol_sensitivity.py: train up to the 80th-percentile timestamp."""
    t = full["timestamp"].quantile(CUT_QUANTILE)
    train = full[full["timestamp"] <= t]
    test = full[full["timestamp"] > t].sort_values("timestamp").groupby("user_id").head(1)
    return train, test[test["user_id"].isin(set(train["user_id"]))]


def rating_shift():
    rows = []
    cols = ["user_id", "parent_asin", "rating", "timestamp"]
    for scen in ("scenario_2cat", "scenario_4cat"):
        tr = pd.read_csv(SCEN_DIR / f"{scen}_train.csv", usecols=cols)
        te = pd.read_csv(SCEN_DIR / f"{scen}_test.csv", usecols=cols)
        full = pd.concat([tr, te], ignore_index=True)
        splits = {"random_loo": random_loo_split(full), "user_temporal": (tr, te),
                  "global_temporal": global_temporal_split(full)}
        for prot, (train, test) in splits.items():
            test = test[test["user_id"].isin(set(train["user_id"]))
                        & test["parent_asin"].isin(set(train["parent_asin"]))]
            mu_train, mu_test = train["rating"].mean(), test["rating"].mean()
            rows.append({"scenario": scen, "protocol": prot, "n_test": len(test),
                         "mean_train": mu_train, "mean_test": mu_test, "shift": mu_test - mu_train,
                         "share_5star_test": (test["rating"] == 5).mean(),
                         "MAE_Random": (test["rating"] - mu_train).abs().mean()})
    return pd.DataFrame(rows)


def kendall_personalized():
    path = OUT_DIR / "split_comparison.csv"
    if not path.exists():
        raise SystemExit(f"[!] {path} not found; run src/split_protocol_sensitivity.py first.")
    df = pd.read_csv(path)
    df = df[~df["model"].isin(BASELINES)]
    rows = []
    for (scen, scheme), g in df.groupby(["scenario", "neg_scheme"]):
        piv = g.pivot(index="model", columns="protocol", values="NDCG@10")
        for a, b in PAIRS:
            tau, p = kendalltau(piv[a], piv[b])
            rows.append({"scenario": scen, "neg_scheme": scheme, "protocol_A": a, "protocol_B": b,
                         "kendall_tau": tau, "p_value": p, "n_models": len(piv)})
    return pd.DataFrame(rows)


def main():
    shift = rating_shift()
    shift.to_csv(OUT_DIR / "rating_shift.csv", index=False)
    print("(a) Rating shift by protocol")
    print(shift.round(3).to_string(index=False))
    tau = kendall_personalized()
    tau.to_csv(OUT_DIR / "kendall_tau_personalized.csv", index=False)
    print("\n(b) Kendall's tau, nine personalized models")
    print(tau.round(4).to_string(index=False))
    print(f"\nRange: {tau['kendall_tau'].min():.2f} to {tau['kendall_tau'].max():.2f}; "
          f"largest p = {tau['p_value'].max():.4f}")


if __name__ == "__main__":
    main()
