# Source code

The scripts are run from the repository root, in the order below. Each one also works when the
scripts and the data folders sit side by side in a single folder.

1. `build_scenarios.py` writes the full train and test files of each scenario to `scenarios/`. By
   default it restores the released splits in `scenarios_public/` and re-attaches the review text
   from the Amazon Reviews 2023 files in `data/`; with `--mode research` it runs the scenario stage
   on existing per-category files, and with `--mode fresh` it also runs the 10-core filter, the
   fixed-seed user sample, and the item clean-up on the joined per-category files.
2. `run_recommendation_models.py` trains and evaluates the models under the `user_temporal`
   protocol and writes `model_results/all_results.csv`, `paired_tests.csv`, and
   `tercile_results.csv`.
3. `split_protocol_sensitivity.py` builds the `random_loo` and `global_temporal` splits, measures
   their leakage, evaluates the same models, and writes the files in `model_results/split_protocol/`.
4. `verify_manuscript_numbers.py` recomputes the figures quoted in the article and writes
   `verification_report.md`.
5. `supplementary_checks.py` computes the rating shift by protocol and Kendall's tau on the nine
   personalized models (`rating_shift.csv`, `kendall_tau_personalized.csv`).
6. `export_identifier_splits.py` writes the identifier-level splits and `MANIFEST.csv` to
   `scenarios_public/`. It is needed only after a fresh build.

Hyperparameters, the random seed, and the number of bootstrap resamples are defined as constants
at the top of `run_recommendation_models.py`.
