#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core model suite and evaluation module for the study:

    "Protocol sensitivity in offline evaluation of e-commerce recommendation"

Trains and evaluates eleven classical approaches per scenario, plus two reference
baselines, and provides the shared evaluation, negative-sampling, tie-handling, and
bootstrap machinery used by split_protocol_sensitivity.py.

Models:
  - Random, MostPopular                         (non-personalized reference baselines)
  - CBF_text, CBF_catalog, CBF_both             (content-based, three feature sources)
  - CF_User, Item_KNN                           (neighborhood, rating-prediction objective)
  - MF                                          (biased matrix factorization, SGD)
  - UserKNN_topN, ItemKNN_topN                  (ranking-oriented neighborhood, implicit)
  - BPR_MF                                      (Bayesian Personalized Ranking, implicit)
  Plus two K=200 neighbor-size sensitivity variants (CF_User_K200, UserKNN_topN_K200).

Key design points:
  - Tie handling: the rank of the true item is (#negatives scoring strictly higher) plus a
    uniform-random tie-break among equal scores (fixed seed); optimistic (wins all ties) and
    pessimistic (loses all ties) bounds are reported as extra columns.
  - Negative sampling: 99 uniform-random negatives (main), 99 popularity-proportional negatives
    (harder sensitivity check), and 99 same-category negatives (category-composition control).
  - Statistics: 95% percentile-bootstrap CIs, paired bootstrap tests with Bonferroni correction.

Metrics: MAE, RMSE (prediction); Precision@10, Recall@10, NDCG@10 (ranking, leave-last-out
with 99 negatives).

HOW TO RUN:
    python run_recommendation_models.py [path/to/scenarios]
(default scenarios directory is ./scenarios)

Author:  Andy Supriyadi (andy.supriyadi@staff.uns.ac.id)
License: MIT
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sk_normalize

SCRIPT_DIR = Path(__file__).resolve().parent
# Works both in the repository layout (scripts in src/, data folders at the project root)
# and in a flat layout (scripts and data folders side by side).
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
SCENARIOS_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_DIR / "scenarios"
OUT_DIR = PROJECT_DIR / "model_results"
OUT_DIR.mkdir(exist_ok=True)

SCENARIOS = ["scenario_2cat", "scenario_3cat", "scenario_4cat"]
TOP_K = 10
N_NEIGHBORS = 50           # neighbor cut-off for CF / Item-KNN (standard, compute-efficient)
MF_FACTORS = 32
MF_EPOCHS = 15
MF_LR = 0.01
MF_REG = 0.02
BPR_FACTORS = 32
BPR_EPOCHS = 20
BPR_LR = 0.05
BPR_REG = 0.01
BPR_BATCH = 512
N_NEG = 99
RANDOM_SEED = 42
BOOTSTRAP_B = 2000          # number of bootstrap resamples
BONFERRONI_ALPHA = 0.05


# ================================================================
# Utility: index mapping & rating matrix
# ================================================================
class IndexMaps:
    def __init__(self, user_ids, item_ids):
        self.user2idx = {u: i for i, u in enumerate(sorted(set(user_ids)))}
        self.item2idx = {it: i for i, it in enumerate(sorted(set(item_ids)))}
        self.idx2item = {i: it for it, i in self.item2idx.items()}
        self.n_users = len(self.user2idx)
        self.n_items = len(self.item2idx)


def build_rating_matrix(train_df, maps):
    # NOTE: the scipy sparse constructor SUMS duplicate (row, col) pairs automatically;
    # deduplicate explicitly first (keep the LAST rating per user-item pair) as a safeguard,
    # regardless of the state of the source data.
    dedup_df = train_df.drop_duplicates(subset=["user_id", "parent_asin"], keep="last")
    n_dropped = len(train_df) - len(dedup_df)
    if n_dropped > 0:
        print(f"      [!] {n_dropped} duplicate (user, item) rows found and dropped before building the rating matrix.")

    rows = dedup_df["user_id"].map(maps.user2idx).values
    cols = dedup_df["parent_asin"].map(maps.item2idx).values
    vals = dedup_df["rating"].values.astype(np.float32)
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(maps.n_users, maps.n_items))
    return mat

# ================================================================
# Model 1: CBF (Content-Based Filtering)
# ================================================================
class CBFModel:
    """Classical content-based filtering with different feature sources (content-source ablation):
       source='text'    -> TF-IDF of review text (aggregated per item, TRAIN data only)
       source='catalog' -> TF-IDF of product title + category (static catalog metadata)
       source='both'    -> concatenation of the two TF-IDF matrices (each L2-normalized, then hstacked)
    average_rating / rating_number / price from the source files are deliberately NOT used: those
    aggregate values include reviews from the TEST period (temporal leakage)."""
    def __init__(self, source="text"):
        self.source = source

    def fit(self, train_df, maps):
        order = [maps.idx2item[i] for i in range(maps.n_items)]
        mats = []
        if self.source in ("text", "both"):
            item_text = train_df.groupby("parent_asin")["text"].apply(
                lambda s: " ".join(s.fillna("").astype(str))).reindex(order, fill_value="")
            mats.append(sk_normalize(TfidfVectorizer(max_features=3000, stop_words="english").fit_transform(item_text)))
        if self.source in ("catalog", "both"):
            cols = [c for c in ("product_title", "categories") if c in train_df.columns]
            first = train_df.groupby("parent_asin")[cols].first().fillna("").astype(str)
            docs = first.agg(" ".join, axis=1).reindex(order, fill_value="")
            mats.append(sk_normalize(TfidfVectorizer(max_features=3000, stop_words="english").fit_transform(docs)))
        self.item_vectors = (sparse.hstack(mats).tocsr() if len(mats) > 1 else mats[0].tocsr())

        user_profiles = sparse.lil_matrix((maps.n_users, self.item_vectors.shape[1]), dtype=np.float32)
        pos = train_df[train_df["rating"] >= 4]
        for uid, grp in pos.groupby("user_id"):
            u_idx = maps.user2idx[uid]
            item_idxs = [maps.item2idx[it] for it in grp["parent_asin"] if it in maps.item2idx]
            if item_idxs:
                user_profiles[u_idx] = self.item_vectors[item_idxs].mean(axis=0)
        self.user_profiles = sk_normalize(user_profiles.tocsr())
        self.item_vectors_norm = sk_normalize(self.item_vectors)
        return self

    def score(self, u_idx, item_idxs):
        profile = self.user_profiles[u_idx]
        if profile.nnz == 0:
            return np.zeros(len(item_idxs))
        return (profile @ self.item_vectors_norm[item_idxs].T).toarray().flatten()

    def predict_rating(self, u_idx, i_idx, global_mean):
        s = self.score(u_idx, [i_idx])[0]
        return global_mean + s * 2.0  # coarse scaling: similarity [0,1] -> rating increment

# ================================================================
# Models 2 & 3: User-CF and Item-KNN (sparse NearestNeighbors)
# ================================================================
class KNNModel:
    """Computes similarity ONCE via sparse matrix multiplication (not brute-force per query),
    which is essential at the scale of tens of thousands of users/items. The rating data is very
    sparse (each user rates only ~10-15 of tens of thousands of items), so sparse @ sparse is far
    more efficient than a brute-force NearestNeighbors that fully recompares on each call."""
    def __init__(self, based_on="user", k=None):
        self.based_on = based_on  # "user" or "item"
        self.k = k or N_NEIGHBORS

    def fit(self, rating_matrix):
        self.rating_matrix = rating_matrix.tocsr()
        self.global_mean = rating_matrix.data.mean() if rating_matrix.nnz > 0 else 3.0
        self.row_mean = np.asarray(rating_matrix.sum(axis=1)).flatten() / np.maximum(
            np.asarray((rating_matrix != 0).sum(axis=1)).flatten(), 1)

        base_matrix = rating_matrix if self.based_on == "user" else rating_matrix.T.tocsr()
        normalized = sk_normalize(base_matrix, axis=1)  # L2-normalize each row -> dot product = cosine sim
        print(f"      Computing sparse similarity matrix ({base_matrix.shape[0]:,} x {base_matrix.shape[0]:,})...")
        t0 = time.time()
        self.sim_matrix = (normalized @ normalized.T).tocsr()  # sparse @ sparse -- efficient on sparse data

        # Significance weighting (Herlocker et al., 1999). Cosine similarity on very sparse
        # vectors can reach 1.0 merely because ONE item happens to be co-rated (especially for
        # users with short histories), without genuine preference similarity. Discounting
        # similarity by the actual co-rating count prevents this "spurious similarity".
        binary_matrix = (base_matrix != 0).astype(np.float32)
        co_rating_counts = (binary_matrix @ binary_matrix.T).tocsr()
        SIGNIFICANCE_THRESHOLD = 5  # common value in the literature (e.g. Herlocker et al., 1999)
        shrink_factor = co_rating_counts.copy()
        shrink_factor.data = np.minimum(shrink_factor.data / SIGNIFICANCE_THRESHOLD, 1.0)
        self.sim_matrix = self.sim_matrix.multiply(shrink_factor).tocsr()
        print(f"      Significance weighting applied (threshold={SIGNIFICANCE_THRESHOLD} co-ratings).")
        print(f"      Done ({time.time()-t0:.0f}s, {self.sim_matrix.nnz:,} non-zero pairs)")
        return self

    def _get_neighbors(self, idx):
        row = self.sim_matrix.getrow(idx)
        sims_all, neigh_all = row.data, row.indices
        mask = neigh_all != idx
        sims_all, neigh_all = sims_all[mask], neigh_all[mask]
        if len(sims_all) > self.k:
            top_k = np.argpartition(-sims_all, self.k)[:self.k]
            sims_all, neigh_all = sims_all[top_k], neigh_all[top_k]
        return sims_all, neigh_all

    def predict_rating(self, u_idx, i_idx):
        return self.score(u_idx, [i_idx])[0]

    def score(self, u_idx, item_idxs):
        item_idxs = np.asarray(item_idxs)
        if self.based_on == "user":
            sims, neigh = self._get_neighbors(u_idx)
            fallback = self.row_mean[u_idx] if self.row_mean[u_idx] > 0 else self.global_mean
            if len(neigh) == 0:
                return np.full(len(item_idxs), fallback)
            sub = self.rating_matrix[neigh][:, item_idxs].toarray()
            valid_mask = sub > 0
            weights = sims[:, None] * valid_mask
            weighted_sum = (sub * weights).sum(axis=0)
            weight_total = weights.sum(axis=0)
            return np.where(weight_total > 0, weighted_sum / np.maximum(weight_total, 1e-9), fallback)
        else:
            # item-based: neighbors differ per candidate -- take similarity between the candidate
            # items (item_idxs) and ALL items the user has rated, vectorized in one pass
            user_row = self.rating_matrix[u_idx]
            rated_items = user_row.indices
            rated_ratings = user_row.data
            if len(rated_items) == 0:
                return np.full(len(item_idxs), self.global_mean)
            sim_block = self.sim_matrix[item_idxs][:, rated_items].toarray()  # (n_cand, n_rated)
            weighted_sum = (sim_block * rated_ratings[None, :]).sum(axis=1)
            weight_total = np.abs(sim_block).sum(axis=1)
            return np.where(weight_total > 0, weighted_sum / np.maximum(weight_total, 1e-9), self.global_mean)

    def score_topn(self, u_idx, item_idxs):
        """Top-N (IMPLICIT) scoring: sum of similarities to co-consumption evidence, WITHOUT using
        rating values -- the standard use of KNN for ranking (rather than for rating prediction)."""
        item_idxs = np.asarray(item_idxs)
        if self.based_on == "user":
            sims, neigh = self._get_neighbors(u_idx)
            if len(neigh) == 0:
                return np.zeros(len(item_idxs))
            consumed = (self.rating_matrix[neigh][:, item_idxs] != 0).toarray()
            return (sims[:, None] * consumed).sum(axis=0)
        rated_items = self.rating_matrix[u_idx].indices
        if len(rated_items) == 0:
            return np.zeros(len(item_idxs))
        return self.sim_matrix[item_idxs][:, rated_items].toarray().sum(axis=1)


class TopNAdapter:
    def __init__(self, knn):
        self.knn = knn

    def score(self, u_idx, item_idxs):
        return self.knn.score_topn(u_idx, item_idxs)

# ================================================================
# Model 4: Matrix Factorization (biased SGD)
# ================================================================
class MFModel:
    def fit(self, train_df, maps, n_factors=MF_FACTORS, epochs=MF_EPOCHS, lr=MF_LR, reg=MF_REG, seed=RANDOM_SEED):
        rng = np.random.default_rng(seed)
        self.global_mean = train_df["rating"].mean()
        self.user_bias = np.zeros(maps.n_users)
        self.item_bias = np.zeros(maps.n_items)
        self.P = rng.normal(0, 0.1, (maps.n_users, n_factors))
        self.Q = rng.normal(0, 0.1, (maps.n_items, n_factors))

        u_idx = train_df["user_id"].map(maps.user2idx).values
        i_idx = train_df["parent_asin"].map(maps.item2idx).values
        ratings = train_df["rating"].values.astype(np.float32)
        n = len(ratings)

        for epoch in range(epochs):
            perm = rng.permutation(n)
            sq_err_sum = 0.0
            for idx in perm:
                u, i, r = u_idx[idx], i_idx[idx], ratings[idx]
                pred = self.global_mean + self.user_bias[u] + self.item_bias[i] + self.P[u].dot(self.Q[i])
                err = r - pred
                sq_err_sum += err ** 2
                self.user_bias[u] += lr * (err - reg * self.user_bias[u])
                self.item_bias[i] += lr * (err - reg * self.item_bias[i])
                p_u = self.P[u].copy()
                self.P[u] += lr * (err * self.Q[i] - reg * self.P[u])
                self.Q[i] += lr * (err * p_u - reg * self.Q[i])
            rmse = np.sqrt(sq_err_sum / n)
            print(f"      MF epoch {epoch+1}/{epochs}: train_RMSE={rmse:.4f}")
        return self

    def predict_rating(self, u_idx, i_idx):
        return self.global_mean + self.user_bias[u_idx] + self.item_bias[i_idx] + self.P[u_idx].dot(self.Q[i_idx])

    def score(self, u_idx, item_idxs):
        return np.array([self.predict_rating(u_idx, i) for i in item_idxs])

# ================================================================
# BPR-MF (implicit matrix factorization, Rendle et al.) -- mini-batch SGD
# ================================================================
class BPRMF:
    """Trained to RANK (implicit feedback): items the user consumed should score higher than
    random non-consumed items. This differs from rating-prediction MF, which only learns from the
    rating values of observed items."""
    def fit(self, train_df, maps, n_factors=BPR_FACTORS, epochs=BPR_EPOCHS, lr=BPR_LR,
            reg=BPR_REG, batch=BPR_BATCH, seed=RANDOM_SEED):
        rng = np.random.default_rng(seed)
        u_all = train_df["user_id"].map(maps.user2idx).values.astype(np.int64)
        i_all = train_df["parent_asin"].map(maps.item2idx).values.astype(np.int64)
        n, n_items = len(u_all), maps.n_items
        codes = np.unique(u_all * n_items + i_all)     # consumed (user, item) pairs
        self.P = rng.normal(0, 0.1, (maps.n_users, n_factors))
        self.Q = rng.normal(0, 0.1, (n_items, n_factors))
        self.b = np.zeros(n_items)
        for epoch in range(epochs):
            perm = rng.permutation(n)
            loss_sum = 0.0
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                u, i = u_all[idx], i_all[idx]
                j = rng.integers(0, n_items, size=len(idx))
                for _ in range(5):   # rejection sampling: a negative must not be an item the user consumed
                    c = u * n_items + j
                    pos = np.searchsorted(codes, c)
                    bad = (pos < len(codes)) & (codes[np.minimum(pos, len(codes) - 1)] == c)
                    if not bad.any():
                        break
                    j[bad] = rng.integers(0, n_items, size=int(bad.sum()))
                pu, qi, qj = self.P[u], self.Q[i], self.Q[j]
                x = self.b[i] - self.b[j] + (pu * (qi - qj)).sum(axis=1)
                sig = expit(-x)[:, None]
                loss_sum += float(np.logaddexp(0, -x).sum())
                np.add.at(self.P, u, lr * (sig * (qi - qj) - reg * pu))
                np.add.at(self.Q, i, lr * (sig * pu - reg * qi))
                np.add.at(self.Q, j, lr * (-sig * pu - reg * qj))
                np.add.at(self.b, i, lr * (sig[:, 0] - reg * self.b[i]))
                np.add.at(self.b, j, lr * (-sig[:, 0] - reg * self.b[j]))
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"      BPR epoch {epoch+1}/{epochs}: loss/sample={loss_sum / n:.4f}")
        return self

    def score(self, u_idx, item_idxs):
        item_idxs = np.asarray(item_idxs)
        return self.Q[item_idxs] @ self.P[u_idx] + self.b[item_idxs]


# ================================================================
# Reference baselines: Random & MostPopular
# ================================================================
class RandomBaseline:
    """Random ranking score; rating prediction = training-set global mean."""
    def __init__(self, seed=RANDOM_SEED):
        self.rng = np.random.default_rng(seed)

    def fit(self, train_df):
        self.global_mean = float(train_df["rating"].mean())
        return self

    def score(self, u_idx, item_idxs):
        return self.rng.random(len(item_idxs))

    def predict_rating(self, u_idx, i_idx):
        return self.global_mean


class MostPopularBaseline:
    """Ranking score = training-set interaction count of the item; rating prediction = item mean."""
    def fit(self, rating_matrix):
        binary = (rating_matrix != 0)
        self.item_count = np.asarray(binary.sum(axis=0)).flatten().astype(float)
        sums = np.asarray(rating_matrix.sum(axis=0)).flatten()
        self.global_mean = float(rating_matrix.data.mean())
        self.item_mean = np.where(self.item_count > 0, sums / np.maximum(self.item_count, 1), self.global_mean)
        return self

    def score(self, u_idx, item_idxs):
        return self.item_count[np.asarray(item_idxs)]

    def predict_rating(self, u_idx, i_idx):
        return float(self.item_mean[i_idx])

# ================================================================
# Evaluation instances & popularity-proportional negatives
# ================================================================
def prepare_instances(test_df, maps):
    inst = []
    for row in test_df.itertuples(index=False):
        if row.user_id not in maps.user2idx or row.parent_asin not in maps.item2idx:
            continue
        negs = [maps.item2idx[it] for it in str(row.negative_samples).split(",") if it in maps.item2idx]
        inst.append((maps.user2idx[row.user_id], maps.item2idx[row.parent_asin], float(row.rating), negs))
    return inst


def build_popularity_instances(instances, train_df, test_df, maps, item_count, n_neg=N_NEG, seed=RANDOM_SEED):
    """Negatives ~ proportional to item popularity (train), excluding any item the user has
    consumed (train + test). Harder than uniform negatives -- a sampled-metric sensitivity check."""
    rng = np.random.default_rng(seed)
    hist = {}
    for df in (train_df, test_df):
        for u, it in zip(df["user_id"].values, df["parent_asin"].values):
            if u in maps.user2idx and it in maps.item2idx:
                hist.setdefault(maps.user2idx[u], set()).add(maps.item2idx[it])
    cdf = np.cumsum(item_count)
    cdf = cdf / cdf[-1]
    out = []
    for (u, i, r, _) in instances:
        h = hist.get(u, set())
        chosen, seen = [], set()
        while len(chosen) < n_neg:
            for d in np.searchsorted(cdf, rng.random(400)):
                d = int(min(d, len(cdf) - 1))
                if d in h or d in seen:
                    continue
                seen.add(d)
                chosen.append(d)
                if len(chosen) == n_neg:
                    break
        out.append((u, i, r, chosen))
    return out


def build_samecat_instances(instances, train_df, test_df, maps, n_neg=N_NEG, seed=RANDOM_SEED):
    """Uniform-random negatives but ONLY from the same category as the true item, excluding any
    item the user has consumed. Neutralizes the "negatives from other categories are easy to tell
    apart" effect, so cross-scenario comparison (2/3/4 categories) is not biased by the category
    composition of the negatives."""
    rng = np.random.default_rng(seed)
    order = [maps.idx2item[i] for i in range(maps.n_items)]
    item_cat = train_df.drop_duplicates("parent_asin").set_index("parent_asin")["category_label"].reindex(order)
    codes, uniques = pd.factorize(item_cat)
    pools = {c: np.where(codes == c)[0] for c in range(len(uniques))}
    hist = {}
    for df in (train_df, test_df):
        for u, it in zip(df["user_id"].values, df["parent_asin"].values):
            if u in maps.user2idx and it in maps.item2idx:
                hist.setdefault(maps.user2idx[u], set()).add(maps.item2idx[it])
    out = []
    for (u, i, r, _) in instances:
        pool = pools.get(int(codes[i]), np.array([], dtype=int))
        h = hist.get(u, set())
        size = min(len(pool), n_neg + len(h) + 5)
        chosen = []
        while size > 0:
            cand = rng.choice(pool, size=size, replace=False)
            chosen = [int(x) for x in cand if int(x) != i and int(x) not in h][:n_neg]
            if len(chosen) >= n_neg or size >= len(pool):
                break
            size = min(len(pool), size * 2)
        out.append((u, i, r, chosen))
    return out

# ================================================================
# Evaluation: MAE/RMSE (prediction) + Precision/Recall/NDCG@K (ranking)
# ================================================================
def evaluate_model(model_name, score_fn, predict_fn, instances, k=TOP_K, seed=RANDOM_SEED):
    """Summary + PER-INSTANCE arrays (for bootstrap).
    Ties: rank of the true item = (#negatives scoring HIGHER) + a random tie-break among EQUAL
    scores. Optimistic (wins all ties) and pessimistic (loses all ties) bounds are also computed.
    predict_fn=None -> pure-ranking model (MAE/RMSE = NaN)."""
    rng = np.random.default_rng(seed)
    abs_err, sq_err, hit, ndcg, tied, hit_opt, hit_pes = [], [], [], [], [], [], []
    for (u_idx, true_i, rating, negs) in instances:
        if predict_fn is None:
            abs_err.append(np.nan); sq_err.append(np.nan)
        else:
            err = predict_fn(u_idx, true_i) - rating
            abs_err.append(abs(err)); sq_err.append(err ** 2)
        scores = np.asarray(score_fn(u_idx, [true_i] + negs), dtype=float)
        true_s, neg_s = scores[0], scores[1:]
        greater = int((neg_s > true_s).sum())
        ties = int((neg_s == true_s).sum())
        rank = greater + (int(rng.integers(0, ties + 1)) if ties > 0 else 0)
        h = 1.0 if rank < k else 0.0
        hit.append(h)
        ndcg.append(1.0 / np.log2(rank + 2) if h else 0.0)
        tied.append(1.0 if ties > 0 else 0.0)
        hit_opt.append(1.0 if greater < k else 0.0)
        hit_pes.append(1.0 if (greater + ties) < k else 0.0)

    arr = {"abs_err": np.array(abs_err), "sq_err": np.array(sq_err), "hit": np.array(hit), "ndcg": np.array(ndcg)}
    summary = {
        "model": model_name,
        "MAE": float(arr["abs_err"].mean()),
        "RMSE": float(np.sqrt(arr["sq_err"].mean())),
        f"Precision@{k}": float(arr["hit"].mean() / k),
        f"Recall@{k}": float(arr["hit"].mean()),
        f"NDCG@{k}": float(arr["ndcg"].mean()),
        "tie_rate": float(np.mean(tied)),
        f"Recall@{k}_optimisticTies": float(np.mean(hit_opt)),
        f"Recall@{k}_pessimisticTies": float(np.mean(hit_pes)),
        "n_evaluated": len(hit),
    }
    return summary, arr


# ================================================================
# Bootstrap CI + paired tests
# ================================================================
STAT_NAMES = ("MAE", "RMSE", "Recall@10", "NDCG@10")


def bootstrap_all(per_model, B=BOOTSTRAP_B, seed=RANDOM_SEED, chunk=50):
    """Resample the SAME test instances for every model (-> valid paired comparison)."""
    models = list(per_model.keys())
    n = len(per_model[models[0]]["hit"])
    rng = np.random.default_rng(seed)
    stats = {m: {s: np.empty(B) for s in STAT_NAMES} for m in models}
    done = 0
    while done < B:
        c = min(chunk, B - done)
        idx = rng.integers(0, n, size=(c, n))
        sl = slice(done, done + c)
        for m in models:
            a = per_model[m]
            stats[m]["MAE"][sl] = a["abs_err"][idx].mean(axis=1)
            stats[m]["RMSE"][sl] = np.sqrt(a["sq_err"][idx].mean(axis=1))
            stats[m]["Recall@10"][sl] = a["hit"][idx].mean(axis=1)
            stats[m]["NDCG@10"][sl] = a["ndcg"][idx].mean(axis=1)
        done += c
    return stats


def point_stat(arr, name):
    return {"MAE": lambda: arr["abs_err"].mean(),
            "RMSE": lambda: np.sqrt(arr["sq_err"].mean()),
            "Recall@10": lambda: arr["hit"].mean(),
            "NDCG@10": lambda: arr["ndcg"].mean()}[name]()


PAIRS = [  # (metric, A, B) -> difference A - B
    ("MAE", "MF", "CF_User"), ("MAE", "MF", "Item_KNN"), ("MAE", "MF", "CBF_text"),
    ("MAE", "CF_User", "MostPopular"),
    ("RMSE", "MF", "CF_User"),
    ("NDCG@10", "CBF_text", "MostPopular"), ("NDCG@10", "CF_User", "MostPopular"),
    ("NDCG@10", "Item_KNN", "MostPopular"), ("NDCG@10", "MF", "Random"),
    ("NDCG@10", "MF", "MostPopular"), ("NDCG@10", "CF_User", "Item_KNN"),
    ("NDCG@10", "UserKNN_topN", "CF_User"), ("NDCG@10", "ItemKNN_topN", "Item_KNN"),
    ("NDCG@10", "BPR_MF", "MF"), ("NDCG@10", "BPR_MF", "MostPopular"),
    ("NDCG@10", "BPR_MF", "CBF_text"), ("NDCG@10", "ItemKNN_topN", "MostPopular"),
    ("NDCG@10", "UserKNN_topN", "MostPopular"),
    ("Recall@10", "CBF_text", "MostPopular"), ("Recall@10", "BPR_MF", "MostPopular"),
    ("Recall@10", "MF", "Random"),
    ("NDCG@10", "CBF_both", "CBF_text"), ("NDCG@10", "CBF_catalog", "CBF_text"),
    ("NDCG@10", "CBF_both", "MostPopular"), ("Recall@10", "CBF_both", "CBF_text"),
    ("NDCG@10", "CBF_catalog", "MostPopular"), ("NDCG@10", "UserKNN_topN_K200", "UserKNN_topN"),
    ("MAE", "CF_User_K200", "CF_User"),
]

def paired_tests(scenario, scheme, per_model, stats):
    models = set(per_model.keys())
    valid = [p for p in PAIRS if p[1] in models and p[2] in models
             and (scheme == "uniform" or p[0] not in ("MAE", "RMSE"))]  # MAE/RMSE do not depend on negatives
    m_tests = max(len(valid), 1)
    B = len(next(iter(stats.values()))["MAE"])
    rows = []
    for metric, a, b in valid:
        diff_boot = stats[a][metric] - stats[b][metric]
        if np.isnan(diff_boot).any():
            continue
        diff_pt = point_stat(per_model[a], metric) - point_stat(per_model[b], metric)
        lo, hi = np.percentile(diff_boot, [2.5, 97.5])
        p = min((2 * min((diff_boot <= 0).sum(), (diff_boot >= 0).sum()) + 1) / (B + 1), 1.0)
        rows.append({"scenario": scenario, "neg_scheme": scheme, "metric": metric, "A": a, "B": b,
                     "diff(A-B)": diff_pt, "CI95_lo": lo, "CI95_hi": hi, "p_boot": p,
                     "signif_Bonferroni": bool(p < BONFERRONI_ALPHA / m_tests)})
    return rows


def fmt_ci(v, lo, hi):
    if np.isnan(v):
        return "n/a"
    return f"{v:.3f} [{lo:.3f},{hi:.3f}]"


def tercile_analysis(scenario, instances, per_model, item_count, B=1000, seed=RANDOM_SEED):
    """Ranking performance by the popularity of the TRUE item (item terciles by training-set
    interaction count): Tail / Mid / Head. Bootstrap is paired across models (same resample
    indices)."""
    pct = pd.Series(item_count).rank(method="first", pct=True).values
    terc = np.where(pct <= 1 / 3, 0, np.where(pct <= 2 / 3, 1, 2))
    true_idx = np.array([i for (_, i, _, _) in instances])
    grp = terc[true_idx]
    rng = np.random.default_rng(seed)
    rows = []
    for name, g in (("Tail", 0), ("Mid", 1), ("Head", 2)):
        mask = np.where(grp == g)[0]
        n = len(mask)
        if n == 0:
            continue
        idx = rng.integers(0, n, size=(B, n))
        for m, arr in per_model.items():
            h, nd = arr["hit"][mask], arr["ndcg"][mask]
            hb, nb = h[idx].mean(axis=1), nd[idx].mean(axis=1)
            rows.append({"scenario": scenario, "tercile": name, "model": m, "n": n,
                         "Recall@10": float(h.mean()), "R_lo": float(np.percentile(hb, 2.5)), "R_hi": float(np.percentile(hb, 97.5)),
                         "NDCG@10": float(nd.mean()), "N_lo": float(np.percentile(nb, 2.5)), "N_hi": float(np.percentile(nb, 97.5)),
                         "mean_train_count_true_item": float(item_count[true_idx[mask]].mean())})
    return rows

def run_scenario(scenario_name):
    print("=" * 80)
    print(f"SCENARIO: {scenario_name}")
    print("=" * 80)
    train_path = SCENARIOS_DIR / f"{scenario_name}_train.csv"
    test_path = SCENARIOS_DIR / f"{scenario_name}_test.csv"
    if not train_path.exists() or not test_path.exists():
        print("  [!] Scenario files not found, skipping.\n")
        return [], [], []

    train_df = pd.read_csv(train_path, low_memory=False)
    test_df = pd.read_csv(test_path, low_memory=False)
    maps = IndexMaps(train_df["user_id"], train_df["parent_asin"])
    rating_matrix = build_rating_matrix(train_df, maps)
    print(f"  train={len(train_df):,}, test={len(test_df):,}, n_users={maps.n_users:,}, n_items={maps.n_items:,}\n")
    global_mean = train_df["rating"].mean()

    inst = {"uniform": prepare_instances(test_df, maps)}
    pop = MostPopularBaseline().fit(rating_matrix)
    print("  Building popularity-proportional negatives (sensitivity check)...")
    inst["popularity"] = build_popularity_instances(inst["uniform"], train_df, test_df, maps, pop.item_count)
    if "category_label" in train_df.columns:
        print("  Building same-category negatives (category-composition control)...")
        inst["samecat"] = build_samecat_instances(inst["uniform"], train_df, test_df, maps)
    else:
        print("  [!] column category_label missing -> same-category scheme skipped")
    schemes = list(inst.keys())

    summaries = []
    per_model = {sc: {} for sc in schemes}

    def run_one(name, score_fn, predict_fn):
        t0 = time.time()
        msg, mae = [], np.nan
        for scheme in schemes:
            # rating prediction (MAE/RMSE) does not depend on negatives -> compute once (uniform scheme)
            s_, arr = evaluate_model(name, score_fn, predict_fn if scheme == "uniform" else None, inst[scheme])
            s_["scenario"], s_["neg_scheme"] = scenario_name, scheme
            summaries.append(s_); per_model[scheme][name] = arr
            if scheme == "uniform":
                mae = s_["MAE"]
            msg.append(f"{scheme[:4]}: R@10={s_['Recall@10']:.3f} NDCG={s_['NDCG@10']:.3f}")
        mae_txt = "n/a" if np.isnan(mae) else f"{mae:.3f}"
        print(f"        done ({time.time()-t0:.0f}s): MAE={mae_txt} | " + " | ".join(msg) + "\n")

    print("  [1/13] Random baseline...")
    rnd = RandomBaseline().fit(train_df)
    run_one("Random", rnd.score, rnd.predict_rating)
    print("  [2/13] MostPopular baseline...")
    run_one("MostPopular", pop.score, pop.predict_rating)
    for tag, src in (("3", "text"), ("4", "catalog"), ("5", "both")):
        print(f"  [{tag}/13] CBF source={src}...")
        cbf = CBFModel(source=src).fit(train_df, maps)
        run_one(f"CBF_{src}", cbf.score, (lambda c: (lambda u, i: c.predict_rating(u, i, global_mean)))(cbf))
    print("  [6/13] CF (user-based, rating-prediction objective)...")
    user_cf = KNNModel(based_on="user").fit(rating_matrix)
    run_one("CF_User", user_cf.score, user_cf.predict_rating)
    print("  [7/13] Item-KNN (rating-prediction objective)...")
    item_knn = KNNModel(based_on="item").fit(rating_matrix)
    run_one("Item_KNN", item_knn.score, item_knn.predict_rating)
    print("  [8/13] Matrix Factorization (rating-prediction objective)...")
    mf = MFModel().fit(train_df, maps)
    run_one("MF", mf.score, mf.predict_rating)
    print("  [9/13] UserKNN top-N (implicit score, no rating)...")
    run_one("UserKNN_topN", TopNAdapter(user_cf).score, None)
    print("  [10/13] ItemKNN top-N (implicit score, no rating)...")
    run_one("ItemKNN_topN", TopNAdapter(item_knn).score, None)
    print("  [11/13] BPR-MF (implicit, ranking objective)...")
    bpr = BPRMF().fit(train_df, maps)
    run_one("BPR_MF", bpr.score, None)
    print("  [12/13] Neighbor-size K=200 sensitivity: CF (user-based, rating-prediction)...")
    user_cf200 = KNNModel(based_on="user", k=200).fit(rating_matrix)
    run_one("CF_User_K200", user_cf200.score, user_cf200.predict_rating)
    print("  [13/13] Neighbor-size K=200 sensitivity: UserKNN top-N...")
    run_one("UserKNN_topN_K200", TopNAdapter(user_cf200).score, None)

    print(f"  Bootstrap {BOOTSTRAP_B} resamples x {len(schemes)} negative schemes (95% CI + paired tests)...")
    t0 = time.time()
    pair_rows = []
    for scheme in schemes:
        stats = bootstrap_all(per_model[scheme])
        for s in summaries:
            if s["neg_scheme"] != scheme:
                continue
            for name in STAT_NAMES:
                lo, hi = np.percentile(stats[s["model"]][name], [2.5, 97.5])
                s[f"{name}_CI_lo"], s[f"{name}_CI_hi"] = float(lo), float(hi)
        pair_rows.extend(paired_tests(scenario_name, scheme, per_model[scheme], stats))
    tercile_rows = tercile_analysis(scenario_name, inst["uniform"], per_model["uniform"], pop.item_count)
    print(f"        done ({time.time()-t0:.0f}s)\n")
    return summaries, pair_rows, tercile_rows

def main():
    print(f"Scenarios folder: {SCENARIOS_DIR.resolve()}\n")
    all_results, all_pairs, all_terc = [], [], []
    for scenario_name in SCENARIOS:
        s, p, t = run_scenario(scenario_name)
        all_results.extend(s); all_pairs.extend(p); all_terc.extend(t)
    if not all_results:
        return

    df = pd.DataFrame(all_results)
    cols_front = ["scenario", "neg_scheme", "model", "MAE", "RMSE", "Precision@10", "Recall@10", "NDCG@10",
                  "tie_rate", "Recall@10_optimisticTies", "Recall@10_pessimisticTies", "n_evaluated"]
    ci_cols = [c for c in df.columns if c.endswith("_CI_lo") or c.endswith("_CI_hi")]
    df = df[cols_front + ci_cols]
    df.to_csv(OUT_DIR / "all_results.csv", index=False)

    def table(sub, with_pred):
        d = {"scenario": sub["scenario"], "model": sub["model"]}
        if with_pred:
            d["MAE"] = [fmt_ci(r["MAE"], r["MAE_CI_lo"], r["MAE_CI_hi"]) for _, r in sub.iterrows()]
            d["RMSE"] = [fmt_ci(r["RMSE"], r["RMSE_CI_lo"], r["RMSE_CI_hi"]) for _, r in sub.iterrows()]
        d["Recall@10"] = [fmt_ci(r["Recall@10"], r["Recall@10_CI_lo"], r["Recall@10_CI_hi"]) for _, r in sub.iterrows()]
        d["NDCG@10"] = [fmt_ci(r["NDCG@10"], r["NDCG@10_CI_lo"], r["NDCG@10_CI_hi"]) for _, r in sub.iterrows()]
        d["tie_rate"] = sub["tie_rate"].round(2).values
        return pd.DataFrame(d)

    print("=" * 110)
    print("MAIN RESULTS -- uniform-random negatives (value [95% bootstrap CI])")
    print("=" * 110)
    print(table(df[df["neg_scheme"] == "uniform"], True).to_string(index=False))
    for sch, title in (("popularity", "SENSITIVITY 1 -- popularity-proportional negatives (harder)"),
                       ("samecat", "SENSITIVITY 2 -- same-category negatives (category-composition control)")):
        if (df["neg_scheme"] == sch).any():
            print("\n" + "=" * 110)
            print(title)
            print("=" * 110)
            print(table(df[df["neg_scheme"] == sch], False).to_string(index=False))
    print("\n" + "=" * 110)
    print("TIE DIAGNOSTICS (uniform negatives): fair Recall@10 vs optimistic/pessimistic bounds")
    print("=" * 110)
    u = df[df["neg_scheme"] == "uniform"]
    print(u[["scenario", "model", "Recall@10", "Recall@10_optimisticTies", "Recall@10_pessimisticTies", "tie_rate"]].round(3).to_string(index=False))

    tdf = pd.DataFrame(all_terc)
    tdf.to_csv(OUT_DIR / "tercile_results.csv", index=False)
    print("\n" + "=" * 110)
    print("TRUE-ITEM POPULARITY TERCILE ANALYSIS (uniform negatives): Recall@10 [95% CI]")
    print("=" * 110)
    for sc in tdf["scenario"].unique():
        sub = tdf[tdf["scenario"] == sc]
        piv = sub.assign(v=[fmt_ci(r["Recall@10"], r["R_lo"], r["R_hi"]) for _, r in sub.iterrows()]).pivot(index="model", columns="tercile", values="v")
        print(f"--- {sc} (n per tercile: " + ", ".join(f"{t}={int(sub[sub.tercile==t]['n'].iloc[0])}" for t in ['Tail', 'Mid', 'Head']) + ")")
        print(piv[["Tail", "Mid", "Head"]].to_string())

    pdf = pd.DataFrame(all_pairs)
    pdf.to_csv(OUT_DIR / "paired_tests.csv", index=False)
    print("\n" + "=" * 110)
    print("PAIRED TESTS (bootstrap, difference A-B; Bonferroni per scenario & negative scheme)")
    print("=" * 110)
    print(pdf.round(4).to_string(index=False))
    print(f"\nSaved to {OUT_DIR}: all_results.csv, paired_tests.csv, tercile_results.csv")


if __name__ == "__main__":
    main()
