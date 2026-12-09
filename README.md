# protocol-sensitivity-recsys

Code, identifier-level data splits, and result tables accompanying a manuscript on how evaluation
protocols affect offline comparisons of e-commerce recommenders, prepared for submission to a
peer-reviewed journal. The full reference will be added here
once the article is published.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24964390.svg)](https://doi.org/10.5281/zenodo.24964390)

Code: Andy Supriyadi<sup>1,2</sup> ([ORCID](https://orcid.org/0009-0002-5285-2814))

<sup>1</sup> Department of Informatics Engineering, Vocational School, Universitas Sebelas Maret, Surakarta, Indonesia  
<sup>2</sup> Doctoral Program in Engineering Science, Faculty of Engineering, Universitas Negeri Yogyakarta, Yogyakarta, Indonesia

## About this repository

The study asks whether the evaluation protocol, rather than the model, drives the conclusions of an
offline comparison of recommender systems. The model suite, the data, and the metrics are held
fixed, and only three protocol choices are varied: the way interactions are divided into training
and test data, the pool from which the competing candidates of a ranking test are drawn, and the
rule that orders candidates with equal scores.

Three split protocols are compared. `random_loo` holds out one randomly chosen interaction per
user, `user_temporal` holds out each user's last interaction, and `global_temporal` trains only on
interactions before a single cutoff (the 80th percentile of all timestamps) and tests on each
user's first interaction after it. Ranking metrics are computed against 99 sampled negatives drawn
either uniformly from the catalogue (`uniform`) or from the true item's category (`samecat`). Ties
are broken uniformly at random, and the optimistic and pessimistic bounds are reported alongside.

Nine personalized models (three content-based variants, user- and item-based neighbourhood models
and their ranking-oriented counterparts, biased matrix factorization, and BPR-MF) and two
non-personalized baselines (Random and MostPopular) are evaluated under every protocol. The
repository regenerates every number reported in Tables 1 to 6 of the article, together with the
bootstrap confidence intervals and pairwise tests that the tables summarize.

## Contents

| Path | Description |
|---|---|
| `src/download_corpus.py` | Builds the per-category input files from the official 5-core benchmark, raw reviews, and item metadata. |
| `src/build_scenarios.py` | Rebuilds the full scenario files from the corpus, either from the released splits or from scratch. |
| `src/run_recommendation_models.py` | Model suite, evaluation, tie handling, negative sampling, bootstrap intervals, paired tests. |
| `src/split_protocol_sensitivity.py` | The three split protocols, leakage diagnostics, and the rank-reversal analysis. |
| `src/verify_manuscript_numbers.py` | Recomputes each figure quoted in the article from the outputs and reports any mismatch. |
| `src/supplementary_checks.py` | Rating shift by protocol and Kendall's tau without the baselines (Sections 4.3 and 4.5). |
| `src/export_identifier_splits.py` | Writes the identifier-level splits in `scenarios_public/` and their checksums. |
| `figures/fig1_research_design.py` | Draws Figure 1 of the article. |
| `scenarios_public/` | Identifier-level train/test splits for every scenario, with `MANIFEST.csv`. |
| `model_results/` | Result tables produced by the pipeline (see `DATA_DICTIONARY.md`). |
| `DATA_DICTIONARY.md` | Column definitions for every CSV file in the repository. |
| `CITATION.cff`, `.zenodo.json` | Citation and archiving metadata. |

The folders `data/` and `scenarios/` are created locally and are excluded from version control
(see the next section).

## Data

The experiments use the Amazon Reviews 2023 corpus released by the McAuley Lab
(https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), described in Hou et al.,
ACL 2026, doi:10.18653/v1/2026.acl-long.147. Four categories are used: Clothing, Shoes and Jewelry;
Electronics; Sports and Outdoors; and Tools and Home Improvement. The corpus is not redistributed
here; respect the terms of use stated by the dataset's authors.

The scenarios were built in three stages. Stage 0 (`src/download_corpus.py`) takes the user-item
pairs of the official 5-core benchmark of each category, keeps one raw review per pair, attaches
the item metadata (title, price, category path, average rating, and number of ratings), and writes
`data/Product_<category>.csv`. Stage 1 applies an iterative 10-core filter, draws 10,000 qualifying users at random (seed
42), extracts all their interactions with the retained items, and removes items left with fewer
than three interactions, which gives one file per category, `research_<category>.csv`, with
9,971 to 10,000 users. Stage 2 combines these files into nested
scenarios, holds out each user's last interaction by timestamp as the test instance, and draws 99
negatives per test instance uniformly from the scenario's item catalogue, excluding every item in
the user's training or test history:

| Scenario | Categories | Training interactions |
|---|---|---|
| `scenario_2cat` | Clothing, Electronics | 177,959 |
| `scenario_3cat` | Clothing, Electronics, Sports | 321,102 |
| `scenario_4cat` | Clothing, Electronics, Sports, Tools | 433,169 |

The resulting files in `scenarios/` contain review text and product titles copied from the corpus,
so they are kept out of the repository. `scenarios_public/` holds the same splits reduced to
identifiers, ratings, timestamps, category labels, and the sampled negatives, and `MANIFEST.csv`
lists the SHA-256 checksum of each public file.

`src/build_scenarios.py` turns these splits back into full scenario files in one of two modes.
In the default `restore` mode it keeps the released users, items, ratings, timestamps, train-test
assignment, and negatives unchanged, re-attaches the review text, product title, and category path
from the corpus by `(user_id, parent_asin, timestamp)`, and confirms that each rebuilt file reduces
to the released split with an identical checksum. This is the mode that reproduces the article. The
`research` mode runs stage 2 on existing per-category files and, given the files used in the
article, writes byte-identical scenario files. The `fresh` mode runs both stages from the joined
per-category files (`Product_<category>.csv`, see the script's docstring) and, given the same
input files, also reproduces the released scenarios exactly.

```bash
python src/build_scenarios.py                       # restore mode (default)
python src/build_scenarios.py --mode research       # stage 2 from research_<category>.csv
python src/build_scenarios.py --mode fresh          # both stages from the corpus
python src/build_scenarios.py --out other_folder    # write somewhere other than scenarios/
```

Existing files are never overwritten unless `--overwrite` is given. The review files are expected
under their names in the McAuley Lab release (for example `Electronics.jsonl` and
`meta_Electronics.jsonl`, plain or gzipped; CSV exports with the same column names also work).

## Requirements

The published results were produced with Python 3.14.5. The required packages and their exact
versions are listed in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No GPU is needed. The experiments were run on a laptop with an Intel Core i7-6600U processor and
20 GB of RAM under Windows. The two non-cached protocols in `split_protocol_sensitivity.py` take
roughly 40 to 60 minutes on that machine.

## Reproducing the results

All commands are run from the repository root, in this order:

```bash
python src/download_corpus.py              # data/Product_<category>.csv (needed for --mode fresh)
python src/build_scenarios.py              # full scenario files in scenarios/ (restore mode)
python src/run_recommendation_models.py    # model_results/all_results.csv and related tables
python src/split_protocol_sensitivity.py   # model_results/split_protocol/
python src/verify_manuscript_numbers.py    # checks the figures quoted in the article
python src/supplementary_checks.py         # rating shift and tau without baselines
python src/export_identifier_splits.py     # scenarios_public/ (only needed after a fresh build)
python figures/fig1_research_design.py     # Figure 1
```

`split_protocol_sensitivity.py` reuses `model_results/all_results.csv` for the `user_temporal`
protocol, since that protocol is the one evaluated by `run_recommendation_models.py` with the same
code and seed. The verification step writes `verification_report.md`, which compares each number
quoted in the article with the value recomputed from the outputs; the released version reports
agreement for all 14 checked quantities.

The table below links each output to the article.

| Output | Article |
|---|---|
| `model_results/split_protocol/leakage_diagnostics.csv` | Table 1 |
| `model_results/split_protocol/split_comparison.csv` | Tables 2 and 3, Figure 2 |
| `model_results/split_protocol/table4_kendall_tau.csv`, `order_reversals.csv` | Table 4 and Section 4.5 |
| `model_results/all_results.csv` (tie columns) | Table 5 |
| `model_results/all_results.csv` (`uniform` and `samecat` rows) | Table 6 |
| `model_results/split_protocol/rating_shift.csv` | Section 4.3 (rating shift by protocol) |
| `model_results/split_protocol/kendall_tau_personalized.csv` | Section 4.5 (tau without baselines) |
| `model_results/paired_tests.csv` | Bonferroni-corrected pairwise comparisons (Section 3.7) |
| `model_results/split_protocol/verification_report.md` | Check of the figures quoted in the text |

## Notes on reproducibility

A single seed (42) controls user sampling, negative sampling, bootstrap resampling, tie breaking,
and model initialization. Hyperparameters are fixed and identical under every protocol; they are
listed in Table A1 of the article and set as constants at the top of
`run_recommendation_models.py`. Confidence intervals use 2,000 percentile-bootstrap resamples, and
the same resample indices are applied to every model within a scenario so that paired comparisons
are valid. The article reports point estimates in its tables; the intervals are stored in the
`*_CI_lo` and `*_CI_hi` columns of the result files.

The pipeline also computes a popularity-proportional negative-sampling scheme and a 200-neighbour
variant of the neighbourhood models. These additional sensitivity checks appear in the result
tables but are not discussed in the article.

## Citation

If you use this code or the splits, please cite the article. The full reference and DOI will be
added here after publication; until then, `CITATION.cff` gives the provisional reference, and
GitHub shows it under "Cite this repository". Please also cite the Amazon Reviews 2023 corpus.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The identifier-level
splits are derived from the Amazon Reviews 2023 corpus and remain subject to that corpus's terms
of use.

## Contact

Andy Supriyadi, andy.supriyadi@staff.uns.ac.id
