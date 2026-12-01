# Significance of FlyVec against each baseline (issue #70)

w = 11. Difference of the seed means (FlyVec minus baseline) with a 95% interval from 10,000 multi-bootstrap draws of the test items and the seeds, a two-sided p-value, and the p-value after Holm's adjustment over the comparisons of the same test set. Written by `scripts/run_significance.py`.

## TH-SimLex-999: Spearman ρ

743 test items, 3 seeds per model

| FlyVec | baseline | FlyVec Spearman ρ | baseline Spearman ρ | difference | 95% interval | p | p (Holm) | verdict |
|---|---|---|---|---|---|---|---|---|
| FlyVec k = 8 | word2vec binary k = 8 | 0.392 | 0.355 | +0.036 | [-0.040, +0.109] | 0.338 | 0.446 | no significant difference |
| FlyVec k = 8 | word2vec | 0.392 | 0.513 | -0.121 | [-0.194, -0.051] | 0.001 | 0.008 | FlyVec worse |
| FlyVec k = 8 | GloVe | 0.392 | 0.440 | -0.049 | [-0.112, +0.014] | 0.135 | 0.406 | no significant difference |
| FlyVec k = 8 | fastText | 0.392 | 0.548 | -0.157 | [-0.225, -0.087] | < 0.001 | 0.002 | FlyVec worse |
| FlyVec k = 16 | word2vec binary k = 16 | 0.374 | 0.420 | -0.047 | [-0.120, +0.031] | 0.223 | 0.446 | no significant difference |
| FlyVec k = 16 | word2vec | 0.374 | 0.513 | -0.139 | [-0.208, -0.070] | < 0.001 | 0.002 | FlyVec worse |
| FlyVec k = 16 | GloVe | 0.374 | 0.440 | -0.066 | [-0.127, -0.004] | 0.037 | 0.147 | no significant difference |
| FlyVec k = 16 | fastText | 0.374 | 0.548 | -0.174 | [-0.241, -0.108] | < 0.001 | 0.002 | FlyVec worse |
| FlyVec k = 32 | word2vec binary k = 32 | 0.361 | 0.456 | -0.095 | [-0.169, -0.022] | 0.012 | 0.074 | no significant difference |
| FlyVec k = 32 | word2vec | 0.361 | 0.513 | -0.152 | [-0.226, -0.080] | < 0.001 | 0.002 | FlyVec worse |
| FlyVec k = 32 | GloVe | 0.361 | 0.440 | -0.079 | [-0.143, -0.015] | 0.018 | 0.092 | no significant difference |
| FlyVec k = 32 | fastText | 0.361 | 0.548 | -0.187 | [-0.258, -0.116] | < 0.001 | 0.002 | FlyVec worse |

## TH-WordSim-353: Spearman ρ

212 test items, 3 seeds per model

| FlyVec | baseline | FlyVec Spearman ρ | baseline Spearman ρ | difference | 95% interval | p | p (Holm) | verdict |
|---|---|---|---|---|---|---|---|---|
| FlyVec k = 8 | word2vec binary k = 8 | 0.430 | 0.275 | +0.155 | [+0.023, +0.290] | 0.020 | 0.121 | no significant difference |
| FlyVec k = 8 | word2vec | 0.430 | 0.591 | -0.161 | [-0.278, -0.043] | 0.009 | 0.070 | no significant difference |
| FlyVec k = 8 | GloVe | 0.430 | 0.495 | -0.065 | [-0.181, +0.053] | 0.280 | 1.000 | no significant difference |
| FlyVec k = 8 | fastText | 0.430 | 0.650 | -0.220 | [-0.332, -0.103] | < 0.001 | 0.008 | FlyVec worse |
| FlyVec k = 16 | word2vec binary k = 16 | 0.427 | 0.378 | +0.049 | [-0.077, +0.179] | 0.448 | 1.000 | no significant difference |
| FlyVec k = 16 | word2vec | 0.427 | 0.591 | -0.165 | [-0.281, -0.042] | 0.010 | 0.070 | no significant difference |
| FlyVec k = 16 | GloVe | 0.427 | 0.495 | -0.068 | [-0.185, +0.053] | 0.267 | 1.000 | no significant difference |
| FlyVec k = 16 | fastText | 0.427 | 0.650 | -0.223 | [-0.332, -0.107] | < 0.001 | 0.007 | FlyVec worse |
| FlyVec k = 32 | word2vec binary k = 32 | 0.439 | 0.498 | -0.060 | [-0.172, +0.053] | 0.300 | 1.000 | no significant difference |
| FlyVec k = 32 | word2vec | 0.439 | 0.591 | -0.153 | [-0.258, -0.045] | 0.006 | 0.058 | no significant difference |
| FlyVec k = 32 | GloVe | 0.439 | 0.495 | -0.057 | [-0.154, +0.047] | 0.272 | 1.000 | no significant difference |
| FlyVec k = 32 | fastText | 0.439 | 0.650 | -0.211 | [-0.314, -0.111] | < 0.001 | 0.005 | FlyVec worse |

## wisesight_sentiment: macro-F1

2,671 test items, 3 seeds per model

| FlyVec | baseline | FlyVec macro-F1 | baseline macro-F1 | difference | 95% interval | p | p (Holm) | verdict |
|---|---|---|---|---|---|---|---|---|
| FlyVec k = 8 | word2vec binary k = 8 | 0.414 | 0.414 | +0.000 | [-0.022, +0.023] | 0.987 | 1.000 | no significant difference |
| FlyVec k = 8 | word2vec | 0.414 | 0.429 | -0.015 | [-0.036, +0.007] | 0.166 | 1.000 | no significant difference |
| FlyVec k = 8 | GloVe | 0.414 | 0.410 | +0.004 | [-0.015, +0.028] | 0.720 | 1.000 | no significant difference |
| FlyVec k = 8 | fastText | 0.414 | 0.422 | -0.008 | [-0.033, +0.018] | 0.543 | 1.000 | no significant difference |
| FlyVec k = 16 | word2vec binary k = 16 | 0.428 | 0.421 | +0.007 | [-0.019, +0.034] | 0.543 | 1.000 | no significant difference |
| FlyVec k = 16 | word2vec | 0.428 | 0.429 | -0.001 | [-0.020, +0.022] | 0.887 | 1.000 | no significant difference |
| FlyVec k = 16 | GloVe | 0.428 | 0.410 | +0.018 | [-0.005, +0.044] | 0.140 | 1.000 | no significant difference |
| FlyVec k = 16 | fastText | 0.428 | 0.422 | +0.006 | [-0.021, +0.035] | 0.665 | 1.000 | no significant difference |
| FlyVec k = 32 | word2vec binary k = 32 | 0.422 | 0.415 | +0.007 | [-0.016, +0.027] | 0.457 | 1.000 | no significant difference |
| FlyVec k = 32 | word2vec | 0.422 | 0.429 | -0.006 | [-0.024, +0.010] | 0.444 | 1.000 | no significant difference |
| FlyVec k = 32 | GloVe | 0.422 | 0.410 | +0.013 | [-0.006, +0.033] | 0.185 | 1.000 | no significant difference |
| FlyVec k = 32 | fastText | 0.422 | 0.422 | +0.001 | [-0.024, +0.025] | 0.963 | 1.000 | no significant difference |

## prachathai-67k: macro-F1

6,789 test items, 3 seeds per model

| FlyVec | baseline | FlyVec macro-F1 | baseline macro-F1 | difference | 95% interval | p | p (Holm) | verdict |
|---|---|---|---|---|---|---|---|---|
| FlyVec k = 8 | word2vec binary k = 8 | 0.478 | 0.456 | +0.022 | [+0.013, +0.032] | < 0.001 | 0.002 | FlyVec better |
| FlyVec k = 8 | word2vec | 0.478 | 0.480 | -0.002 | [-0.011, +0.007] | 0.621 | 1.000 | no significant difference |
| FlyVec k = 8 | GloVe | 0.478 | 0.463 | +0.015 | [+0.006, +0.024] | 0.002 | 0.018 | FlyVec better |
| FlyVec k = 8 | fastText | 0.478 | 0.482 | -0.004 | [-0.013, +0.004] | 0.324 | 1.000 | no significant difference |
| FlyVec k = 16 | word2vec binary k = 16 | 0.481 | 0.461 | +0.020 | [+0.010, +0.030] | < 0.001 | 0.004 | FlyVec better |
| FlyVec k = 16 | word2vec | 0.481 | 0.480 | +0.001 | [-0.008, +0.009] | 0.879 | 1.000 | no significant difference |
| FlyVec k = 16 | GloVe | 0.481 | 0.463 | +0.018 | [+0.009, +0.027] | < 0.001 | 0.002 | FlyVec better |
| FlyVec k = 16 | fastText | 0.481 | 0.482 | -0.001 | [-0.010, +0.007] | 0.746 | 1.000 | no significant difference |
| FlyVec k = 32 | word2vec binary k = 32 | 0.481 | 0.474 | +0.008 | [-0.004, +0.021] | 0.219 | 1.000 | no significant difference |
| FlyVec k = 32 | word2vec | 0.481 | 0.480 | +0.001 | [-0.008, +0.010] | 0.793 | 1.000 | no significant difference |
| FlyVec k = 32 | GloVe | 0.481 | 0.463 | +0.019 | [+0.009, +0.028] | < 0.001 | 0.002 | FlyVec better |
| FlyVec k = 32 | fastText | 0.481 | 0.482 | -0.001 | [-0.010, +0.008] | 0.837 | 1.000 | no significant difference |

## Number of comparisons by verdict

| task | FlyVec better | FlyVec worse | no significant difference |
|---|---|---|---|
| th-simlex-999 | 0 | 6 | 6 |
| th-wordsim-353 | 0 | 3 | 9 |
| wisesight | 0 | 0 | 12 |
| prachathai | 5 | 0 | 7 |
