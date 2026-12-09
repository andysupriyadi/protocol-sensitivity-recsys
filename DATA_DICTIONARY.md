# Data dictionary

This file describes every CSV file distributed with the repository. Metric values are proportions
between 0 and 1 unless stated otherwise. Ranking metrics use a cutoff of K = 10 and 99 sampled
negatives per test instance (slightly fewer for the `uniform` scheme under `user_temporal`; see
`negative_samples` below). Columns ending in `_CI_lo` and `_CI_hi` hold the lower and upper
bounds of a 95% percentile-bootstrap confidence interval (2,000 resamples).

## Identifier-level splits (`scenarios_public/`)

One training file and one test file per scenario: `scenario_2cat`, `scenario_3cat`, and
`scenario_4cat`. The test files contain the `user_temporal` split, i.e. each user's last
interaction.

| Column | Description |
|---|---|
| `user_id` | Anonymized reviewer identifier, as released in Amazon Reviews 2023. |
| `parent_asin` | Parent product identifier, as released in Amazon Reviews 2023. |
| `rating` | Star rating from 1 to 5. |
| `timestamp` | Time of the review, Unix epoch in milliseconds. |
| `category_label` | Short label of the product category (for example `Sports`). |
| `negative_samples` | Test files only. Comma-separated `parent_asin` values of the 99 negatives sampled uniformly from the scenario's item catalogue, never an item the user has interacted with in either split. Negatives that appear only in test files cannot be scored by the models and are dropped during evaluation, leaving 98.7 to 98.8 negatives per instance on average (minimum 94). |

`MANIFEST.csv` documents each public file:

| Column | Description |
|---|---|
| `file` | File name. |
| `rows` | Number of rows. |
| `columns_kept` | Columns retained in the public file. |
| `columns_dropped` | Columns removed because they contain text or metadata copied from the corpus. |
| `size_MB` | Size of the public file in megabytes. |
| `sha256_public` | SHA-256 checksum of the public file. |
| `sha256_original` | SHA-256 checksum of the full file used in the experiments. |

## Main results (`model_results/`)

Written by `src/run_recommendation_models.py` for the `user_temporal` protocol.

### `all_results.csv`

One row per scenario, negative-sampling scheme, and model.

| Column | Description |
|---|---|
| `scenario` | `scenario_2cat`, `scenario_3cat`, or `scenario_4cat`. |
| `neg_scheme` | `uniform`, `samecat` (same category as the true item), or `popularity` (popularity-proportional, an additional check not used in the article). |
| `model` | Model label, as used in the article's tables. `CF_User_K200` and `UserKNN_topN_K200` are 200-neighbour variants not used in the article. |
| `MAE`, `RMSE` | Rating-prediction error on the 1 to 5 scale. Computed once, in the `uniform` rows; empty for ranking-only models and for the other schemes. |
| `Precision@10` | Equals `Recall@10` divided by 10, since each test instance has one relevant item. |
| `Recall@10`, `NDCG@10` | Ranking metrics with uniform random tie breaking. |
| `tie_rate` | Share of test instances in which the true item's score ties with at least one negative. |
| `Recall@10_optimisticTies` | Recall@10 when the true item wins every tie. |
| `Recall@10_pessimisticTies` | Recall@10 when the true item loses every tie. |
| `n_evaluated` | Number of test instances evaluated. |
| `*_CI_lo`, `*_CI_hi` | Bootstrap interval for `MAE`, `RMSE`, `Recall@10`, and `NDCG@10`. |

### `paired_tests.csv`

Paired bootstrap comparisons between selected model pairs.

| Column | Description |
|---|---|
| `scenario`, `neg_scheme` | As above. |
| `metric` | Metric compared. |
| `A`, `B` | Models compared. |
| `diff(A-B)` | Point estimate of the difference A minus B. |
| `CI95_lo`, `CI95_hi` | Bootstrap interval of the difference. |
| `p_boot` | Two-sided bootstrap p-value. |
| `signif_Bonferroni` | `True` if significant after Bonferroni correction within the scenario and scheme. |

### `tercile_results.csv`

Ranking performance by popularity tercile of the true item, under uniform negatives. An additional
analysis not reported in the article.

| Column | Description |
|---|---|
| `scenario`, `model` | As above. |
| `tercile` | `Tail`, `Mid`, or `Head`, by the true item's training interaction count. |
| `n` | Test instances in the tercile. |
| `Recall@10`, `R_lo`, `R_hi` | Recall@10 and its bootstrap interval. |
| `NDCG@10`, `N_lo`, `N_hi` | NDCG@10 and its bootstrap interval. |
| `mean_train_count_true_item` | Mean training interaction count of the true items in the tercile. |

## Protocol comparison (`model_results/split_protocol/`)

Written by `src/split_protocol_sensitivity.py` and `src/verify_manuscript_numbers.py` for the
two- and four-category scenarios.

### `split_comparison.csv`

| Column | Description |
|---|---|
| `scenario` | `scenario_2cat` or `scenario_4cat`. |
| `protocol` | `random_loo`, `user_temporal`, or `global_temporal`. |
| `neg_scheme` | `uniform` or `samecat`. |
| `model` | Model label. |
| `MAE`, `RMSE`, `Precision@10`, `Recall@10`, `NDCG@10`, `n_evaluated` | As in `all_results.csv`. |
| `*_CI_lo`, `*_CI_hi` | Bootstrap intervals. |

### `leakage_diagnostics.csv`

| Column | Description |
|---|---|
| `scenario`, `protocol` | As above. |
| `n_train`, `n_test` | Training interactions and test instances before excluding users or items unseen in training. |
| `frac_test_with_later_TRAIN_interaction_of_same_user` | Share of test instances whose user has a later interaction in the training set (local-timeline violation). |
| `frac_test_item_with_later_TRAIN_interaction_by_others` | Share of test instances whose item has a later training interaction by another user (global-timeline violation). |

### `table4_kendall_tau.csv`

| Column | Description |
|---|---|
| `scenario`, `neg_scheme` | As above. |
| `protocol_A`, `protocol_B` | Protocol pair compared. |
| `kendall_tau` | Kendall's tau between the NDCG@10 model rankings under the two protocols. |
| `p_value` | p-value of the tau statistic. |
| `n_models` | Number of models ranked. |

### `order_reversals.csv`

Model pairs whose order by NDCG@10 is reversed between two protocols with non-overlapping 95%
intervals under both protocols. Columns: `scenario`, `neg_scheme`, `protocol_A`, `protocol_B`,
`model_1`, `model_2`. The released file contains the header only, because no such reversal was
found.

### `rating_shift.csv`

Written by `src/supplementary_checks.py`.

| Column | Description |
|---|---|
| `scenario`, `protocol` | As above. |
| `n_test` | Evaluated test instances (users and items seen in training). |
| `mean_train`, `mean_test` | Mean rating of the training set and of the evaluated test instances. |
| `shift` | `mean_test` minus `mean_train`. |
| `share_5star_test` | Share of five-star ratings among the evaluated test instances. |
| `MAE_Random` | MAE of a constant prediction equal to `mean_train` (the Random row of Table 2). |

### `kendall_tau_personalized.csv`

As `table4_kendall_tau.csv`, but computed on the nine personalized models only (Random and
MostPopular excluded).

### `mae_rise_by_model.csv`

Relative increase of MAE from `random_loo` to `global_temporal`, in percent, for each
rating-prediction model (rows) and scenario (columns).

### `verification_report.md`

Comparison of each figure quoted in the article with the value recomputed from the files above,
marked `OK` or `CHECK`.
