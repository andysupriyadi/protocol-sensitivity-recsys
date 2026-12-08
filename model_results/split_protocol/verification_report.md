# Manuscript vs. pipeline verification

| Item | Manuscript | Pipeline | Status | Note |
|---|---|---|---|---|
| random_loo: local-timeline leakage | 87.0% - 89.0% | 87.0% - 88.9% | **OK** |  |
| random_loo: global-timeline leakage | 82.0% - 84.0% | 81.5% - 83.6% | **OK** |  |
| user_temporal: global-timeline leakage | 58.0% - 59.0% | 57.6% - 58.8% | **OK** |  |
| global_temporal: excluded test instances | 17.0% - 18.0% | 17.1% - 18.3% | **OK** | share of post-cutoff test instances dropped (user/item unseen in train) |
| MAE rise, Random baseline (both scenarios) | 15.0% - 21.0% | 14.6% - 20.7% | **OK** | per scenario: scenario_2cat=14.6%, scenario_4cat=20.7% |
| NDCG@10 inflation, personalized models | 20.0% - 79.0% | 20.3% - 79.3% | **OK** |  |
| NDCG@10 change, Random baseline (max |%|) | 2.0% | 1.1% | **OK** |  |
| Kendall's tau across protocol pairs | 0.850 - 1.000 | 0.855 - 1.000 | **OK** | 12 protocol-pair comparisons |
| significant rank reversals (uniform) | 0.000 | 0.000 | **OK** | examined: 55 model pairs x 3 protocol pairs x 2 scenarios = 330 |
| significant rank reversals (samecat) | 0.000 | 0.000 | **OK** | examined: 55 model pairs x 3 protocol pairs x 2 scenarios = 330 |
| max optimistic-minus-fair Recall@10 gap | 0.810 | 0.809 | **OK** | largest for CF_User |
| tie rate, CF_User / Item_KNN (all scenarios) | 87.0% - 95.0% | 86.8% - 95.0% | **OK** |  |
| CBF_catalog Recall@10, uniform (4-cat) | 0.585 | 0.585 | **OK** |  |
| CBF_catalog Recall@10, samecat (4-cat) | 0.264 | 0.264 | **OK** |  |

**14 OK, 0 to check.**