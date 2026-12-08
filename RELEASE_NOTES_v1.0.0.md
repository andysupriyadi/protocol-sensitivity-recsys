Release title: v1.0.0, version accompanying the JCTA manuscript

This release contains the code, identifier-level splits, and result tables used in the article
"Protocol Sensitivity in Offline Evaluation of E-Commerce Recommendation: A Comparison of Data
Splits and Negative-Sampling Schemes on Amazon Reviews", prepared for submission to the Journal of Computing
Theories and Applications.

Included in this version:

- a script that rebuilds the full scenario files from the released splits and the corpus;
- the pipeline that trains nine personalized models and two baselines, and
  evaluates them under three split protocols and two negative-sampling schemes;
- the result tables behind Tables 1 to 6, with 95% bootstrap confidence intervals (2,000
  resamples) and Bonferroni-corrected pairwise tests;
- a verification script that recomputes each figure quoted in the article from the outputs
  (all 14 checked quantities agree in this release);
- train-test splits for the two-, three-, and four-category scenarios, keeping only the
  identifier, rating, time, category, and negative-candidate columns, plus SHA-256 checksums of
  the full files used in the experiments.

Review text from Amazon Reviews 2023 is not included. See README.md for how to obtain the corpus
and rebuild the full scenario files.
