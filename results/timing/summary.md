# Training time and speed at use time (issue #71)

One CPU thread for every model. Written by `scripts/run_timing.py`.

## Training, w = 11, mean ± std over 3 seeds

| model | epochs | train minutes | times FlyVec | model file MB |
|---|---|---|---|---|
| FlyVec | 3 | 4.51 ± 0.21 | 1.00 | 61.0 |
| word2vec | 3 | 3.61 ± 0.26 | 0.80 | 23.6 |
| fastText | 3 | 6.21 ± 0.10 | 1.38 | 252.5 |
| GloVe | 50 | 19.16 ± 0.50 | 4.25 | 22.9 |

## Use time, median of repeated runs

1,000,000 random word pairs, 1,000 queries over the whole vocabulary, 2,671 wisesight test texts; 7 repeats after a warm-up.

| model | stored as | table MB | similarity of one word pair (ns) | 10 nearest words of one query (µs) | classify one text (µs) |
|---|---|---|---|---|---|
| FlyVec | 400 bits | 1.07 | 71.4 | 523.0 | 23.8 |
| word2vec binary | 300 bits | 0.76 | 42.9 | 365.7 | 22.1 |
| word2vec | 300 float32 | 22.89 | 413.3 | 1184.6 | 20.8 |
| GloVe | 300 float32 | 22.89 | 407.5 | 1178.3 | 20.3 |
| fastText | 300 float32 | 22.89 | 431.0 | 1078.5 | 24.6 |
