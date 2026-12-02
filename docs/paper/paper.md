---
title: Can a Fruit Fly Read Thai? Sparse Binary Word Embeddings for Thai Inspired by the Fruit Fly Brain
authors: Saharat Udomwatthawi^1\*^
affiliation: ^1^Thammasat University, Thailand
emails: Email: mr.saharat.u@gmail.com\*
note: \*Corresponding author
header: The 15^th^ Asia Undergraduate Conference on Computing (AUCC) 2027
keywords: word embedding, FlyVec, sparse binary code, Thai language, semantic search
---

## Abstract

FlyVec is a word embedding modelled on the olfactory circuit of the fruit fly. It learns sparse binary codes with a local winner-take-all rule and no backpropagation, but it has been evaluated only on English. We train FlyVec on Thai for the first time, on 10 million tokens of Thai Wikipedia, and compare it with word2vec, binarized word2vec, GloVe and fastText trained on the same corpus and vocabulary. With 400-bit codes of 50 bytes per word, FlyVec reaches 74% to 76% of the word similarity of word2vec, does not differ significantly from binarized word2vec at the same hash length, and matches word2vec and fastText in news topic classification while being significantly better than GloVe. Its codes are 24 times smaller than dense vectors and are compared 5.8 times faster, but training is not faster and rare words are represented poorly. FlyVec suits memory-limited, topic-oriented semantic search in Thai.

## Introduction

Generative artificial intelligence (AI) is moving from models that answer one prompt at a time to agentic systems that plan, call tools and keep a memory over many steps [1]. Both rely on retrieval. A language model that answers from documents first has to find the passages that mean the same as the question, and an agent has to find the right tool or the right note in its memory [2]. This step is semantic search: text is mapped to vectors, called embeddings, and nearness between vectors stands for nearness in meaning [3], [4]. Embeddings are therefore the part of natural language processing (NLP) that every generative or agentic system runs most often, and their cost in memory and time is paid at every query.

Static word embeddings remain the cheapest way to obtain such vectors. Word2vec learns a dense vector for every word by predicting its neighbours [5], GloVe factorizes the matrix of word co-occurrence counts [6], and fastText adds character n-grams so that rare and unseen words also receive vectors [7]. Contextual models built on the Transformer, such as BERT [8], give better vectors but need hundreds of millions of parameters and a graphics processor. All of these store a word as about 300 floating-point numbers, 1,200 bytes, and compare two words with floating-point arithmetic. For phones, embedded boards and agents that keep a large memory, a smaller and faster representation is attractive, and binary codes that are compared by counting bits are the usual answer [9], [10], [11].

FlyVec takes that idea from biology [12]. In the olfactory circuit of the fruit fly, about 50 projection neurons send an odour to about 2,000 Kenyon cells, and inhibition leaves only the few most active cells firing, so that every odour gets a sparse binary tag and similar odours get overlapping tags [13]. Liang et al. replaced the odour with a window of text and trained the connection weights with a local, winner-take-all learning rule that needs no backpropagation [14]. Each word then becomes a code of 400 bits with only *k* ones. On English, the codes were close to GloVe on word-relatedness test sets, better than binarized dense vectors when the code was short, and close to BERT in document classification, while training took a fraction of the computing resources [12].

All of that evidence is for English. Thai differs in ways that matter for a method built on word windows. Thai is written without spaces between words and without a mark at the end of a sentence, so both the words and the windows come from an automatic segmenter [15]. Compounds are frequent and their segmentation is ambiguous, many test words are therefore out of vocabulary, and Thai resources are far smaller than the 6 billion tokens FlyVec was trained on. To our knowledge, FlyVec has not been evaluated on Thai. It is also unknown whether its accuracy differs significantly from the dense baselines on Thai, and for which kinds of words and tasks it is strong or weak.

This paper has four objectives: (1) to train FlyVec on a Thai corpus for the first time, with a new implementation that runs on a CPU; (2) to compare it with word2vec, binarized word2vec, GloVe and fastText trained on the same corpus and vocabulary, and to test the differences for statistical significance; (3) to compare the time complexity of the methods, both in training and at use time, and their memory; and (4) to find where FlyVec is strong or weak in Thai by analysing rare words, out-of-vocabulary text and topic classification.

## Methodology

Figure 1 shows the workflow. A sample of Thai Wikipedia is collected and prepared once, five embedding techniques are trained on exactly the same tokens and vocabulary, and all of them are evaluated on the same test items. Every configuration is trained with three random seeds. The code, the list of articles and all result files are public [16].

![Workflow of the study: one corpus and one vocabulary for five embedding techniques, evaluated on the same test sets.](figures/workflow.png){full width=168}

### Data Collection

The training corpus comes from the Thai Wikipedia dump of 1 November 2023 (file 20231101.th), which is distributed as plain text. The articles are shuffled with a fixed seed and read in that order until the prepared corpus reaches 10 million tokens, which takes 22,475 articles and gives 1,665,497 sentences. A machine-translated version of OpenWebText, the corpus of the original work, was not used: translated text distorts word frequencies and co-occurrences, the Thai similarity test sets are themselves translations of English ones so the bias would be counted twice, and 6 billion tokens are beyond a CPU study. The size of 10 million tokens was chosen so that every model, window size and seed could be trained on a 4-core CPU.

Four public test sets are used (Table 1). TH-SimLex-999 and TH-WordSim-353 are Thai versions of SimLex-999 [17] and WordSim-353 [18] in which every pair was scored again by Thai speakers [19]. The first measures strict similarity and the second also counts relatedness. Wisesight Sentiment contains social-media messages in four classes (positive, neutral, negative, question) [20], and prachathai-67k contains news articles labelled with one or more of 12 topics [21].

Table: Data sets. Usable word pairs are those whose two words are both in the vocabulary; classification sizes are train / validation / test. {widths=26,26,34}
| Data set | Use | Size |
|---|---|---|
| Thai Wikipedia | training | 10,000,129 tokens |
| TH-SimLex-999 | word similarity | 743 of 999 pairs usable |
| TH-WordSim-353 | word similarity | 212 of 353 pairs usable |
| Wisesight Sentiment | sentiment, 4 classes | 21,628 / 2,404 / 2,671 |
| prachathai-67k | news topics, 12 labels | 54,379 / 6,721 / 6,789 |

### Data Preparation

Wiki markup is removed, Thai digits are converted to Arabic digits and Latin letters are lowercased. Because Thai has no sentence-final mark, a sentence is cut at every line break and at every space that has Thai letters on both sides. This rule keeps expressions such as a Buddhist-era year (พ.ศ. 2563) and English phrases in one piece. Words are segmented with newmm, the dictionary-based maximal-matching tokenizer of PyThaiNLP [15], and tokens without any letter or digit are dropped. The vocabulary is the 20,000 most frequent words, the size used in the original work [12]; it covers 94.3% of the tokens. All five techniques use this vocabulary and no other word, so that differences between them cannot come from different coverage. The test sets are normalized and segmented in the same way.

### Embedding Techniques

**FlyVec.** A window of *w* consecutive words is turned into a binary vector *v* of length 2*N*, with *N* = 20,000. The first *N* positions mark the context words of the window and the last *N* positions mark the word in the middle, the target (Figure 2). The input is connected to *K* = 400 Kenyon cells by a weight matrix *W*. Training minimizes the energy

$$ *E* = − Σ~*A*~ ⟨*W*~*c*~, *v*^*A*^ / *p*⟩ / ‖*W*~*c*~‖ $$

where *A* runs over the windows, *p* holds the probability of every word in the corpus, and *c* = argmax~*μ*~ ⟨*W*~*μ*~, *v*^*A*^⟩ is the cell that responds most to the window [12]. Only this winning cell learns. Its weights move toward the input divided by the word probabilities, so frequent words do not dominate, with the rule of Krotov and Hopfield [14]:

$$ Δ*W*~*c*~ = *ε* (*v*^*A*^ / *p* − ⟨*W*~*c*~, *v*^*A*^ / *p*⟩ *W*~*c*~) $$

The rule is local, needs no gradient of a global loss and keeps every weight vector at unit length. After training, the code of a word is obtained by switching on only its target position, ranking the 400 cells by their response and setting the top *k* cells to 1. The hash length *k* is chosen when the code is read, so one trained model gives codes for every *k*.

![FlyVec: a text window activates the input, the Kenyon cells compete, and the *k* most active cells form the binary code of the target word.](figures/flyvec.png){width=82}

The reference implementation is tied to CUDA. We wrote the method again in NumPy for CPUs with two changes that leave the result unchanged. First, a window is stored as the *w* word indices it contains and never as a vector of 40,000 values, which cuts memory by a factor of about 3,600 at *w* = 11. Second, the weights are kept as a matrix times one scale per cell; the decay term of the update, which touches a whole weight vector, then changes one number, and training became 5.1 times faster. We train for 3 epochs with mini-batches of 1,024 windows and a learning rate *ε* that falls linearly from 0.3 to zero; 0.3 was the best of 0.3, 1 and 3 on three seeds. At *w* = 11 the corpus gives 9.4 million windows, and the energy per window fell in every epoch for every seed, for example from −7,915 to −8,058 and −8,424 for seed 0.

**Word2vec** [5] and **fastText** [7] are trained with gensim [22] as skip-gram models with 300 dimensions, 5 negative samples, the same window and the same 3 epochs as FlyVec. FastText adds 200,000 buckets of character n-grams. **GloVe** [6] is trained with our own implementation: a symmetric co-occurrence matrix weighted by the inverse distance is built from the same sentences (10.6 million non-zero pairs at *w* = 11) and 300-dimensional vectors are fitted with AdaGrad for 50 iterations, the usual setting, with *x*~max~ = 100 and *α* = 0.75. **Binarized word2vec** sets the *k* largest of the 300 values of each word2vec vector to 1 and the rest to 0. It separates the effect of being binary from the effect of the fly's learning rule. A contextual model such as BERT is not a direct competitor here, because it is pretrained on other and far larger data.

### Evaluation

*Word similarity.* The similarity of two words is the cosine of their vectors for every model. For two binary codes with exactly *k* ones the cosine equals the number of shared ones divided by *k*, so cosine, Hamming distance and Jaccard similarity rank the pairs identically. The score is Spearman's ρ between the model's similarities and the human scores, computed on the pairs that all models know.

*Text classification.* A text is represented by the mean of the vectors of its in-vocabulary words; for binary codes this is the share of words that activate each cell. A logistic regression on the standardized features is trained, its regularization strength is chosen on the validation split by macro-F1, and it is scored once on the test split. Multi-label news topics use one classifier per topic. This simple classifier is used on purpose, so that the score reflects the word vectors and not a downstream network.

*Significance.* With three seeds, a difference between two means can come from the particular test items or from the particular seeds. We therefore use the multi-bootstrap [23]: the test items are drawn with replacement, identically for both models so that the comparison is paired [24], and the seeds of each model are drawn with replacement as well. From 10,000 draws we report the 95% percentile interval of the difference and a two-sided p-value, adjusted with Holm's method [25] over the 12 comparisons made on each test set. A difference is called significant when the adjusted p-value is below 0.05 [26].

*Time and memory.* Training time is measured for every model on one CPU thread of the same machine, a 4-core Intel Xeon virtual machine at 2.1 GHz with 16 GB of memory. At use time we measure, also on one thread, the similarity of one million random word pairs and the search for the 10 nearest words among all 20,000, with the binary codes packed into 64-bit words and compared by counting the bits two codes share (popcount), and the dense vectors compared by a dot product of unit vectors.

*Settings.* The window is *w* ∈ {5, 11, 15}, the hash length is *k* ∈ {4, 8, 16, 32, 64}, and the seeds are 0, 1 and 2. Tables report the mean and standard deviation over the seeds at *w* = 11, the window of the original work.

## Results

### Word Similarity and Classification Accuracy

Table 2 lists every model on the four test sets. In word similarity the dense models lead. FastText is the best on both sets (ρ = 0.548 and 0.652), followed by word2vec and GloVe. FlyVec reaches 0.392 on TH-SimLex-999 at *k* = 8 and 0.439 on TH-WordSim-353 at *k* = 32, which is 76% and 74% of word2vec and 89% of GloVe, with a code that is 24 times smaller.

Among the binary codes the ranking depends on the hash length (Figure 3). With short codes (*k* ≤ 8) FlyVec is ahead of binarized word2vec on both sets, most clearly on TH-WordSim-353 (0.430 against 0.287 at *k* = 8). Binarized word2vec is ahead from *k* = 16 on TH-SimLex-999 and from *k* = 32 on TH-WordSim-353, and it keeps improving with *k*, while FlyVec peaks between *k* = 8 and *k* = 32. Hash lengths of 8 to 32 are therefore the useful range for Thai at this corpus size.

Table: Results of all models at *w* = 11 (mean ± standard deviation over three seeds). Bold marks the best binary code and the best dense model in each column. {full widths=25,13,18,19,18,21}
| Model | Bytes per word | TH-SimLex-999 ρ | TH-WordSim-353 ρ | Wisesight macro-F1 | prachathai-67k macro-F1 |
|---|---|---|---|---|---|
| FlyVec *k* = 8 | 50 | 0.392 ± 0.032 | 0.430 ± 0.014 | 0.414 ± 0.006 | 0.477 ± 0.002 |
| FlyVec *k* = 16 | 50 | 0.374 ± 0.013 | 0.427 ± 0.048 | **0.428 ± 0.011** | 0.482 ± 0.004 |
| FlyVec *k* = 32 | 50 | 0.361 ± 0.022 | 0.439 ± 0.017 | 0.422 ± 0.006 | **0.484 ± 0.004** |
| word2vec binary *k* = 8 | 38 | 0.352 ± 0.015 | 0.287 ± 0.033 | 0.410 ± 0.009 | 0.454 ± 0.004 |
| word2vec binary *k* = 16 | 38 | 0.427 ± 0.015 | 0.362 ± 0.010 | 0.423 ± 0.016 | 0.469 ± 0.005 |
| word2vec binary *k* = 32 | 38 | **0.455 ± 0.030** | **0.496 ± 0.010** | 0.412 ± 0.018 | 0.475 ± 0.004 |
| word2vec | 1,200 | 0.513 ± 0.002 | 0.590 ± 0.005 | **0.425 ± 0.003** | 0.480 ± 0.000 |
| GloVe | 1,200 | 0.442 ± 0.003 | 0.496 ± 0.009 | 0.413 ± 0.005 | 0.462 ± 0.002 |
| fastText | 1,200 | **0.548 ± 0.001** | **0.652 ± 0.005** | 0.424 ± 0.003 | **0.483 ± 0.002** |

The window size has a smaller effect (Table 3). FlyVec is best with the shortest window, 0.405 on TH-SimLex-999 and 0.455 on TH-WordSim-353 at *w* = 5, whereas word2vec improves with wider windows. The gap between them is therefore smallest at *w* = 5, where FlyVec reaches 86% and 84% of word2vec, and it widens to 69% and 73% at *w* = 15.

Table: Best FlyVec score (hash length in brackets) and word2vec for each window size *w*, with FlyVec as a share of word2vec (mean of three seeds). {widths=4,17,14,8,17,14,8}
| *w* | FlyVec SimLex (*k*) | word2vec | ratio | FlyVec WordSim (*k*) | word2vec | ratio |
|---|---|---|---|---|---|---|
| 5 | 0.405 (64) | 0.470 | 86% | 0.455 (32) | 0.541 | 84% |
| 11 | 0.392 (8) | 0.513 | 76% | 0.439 (32) | 0.590 | 74% |
| 15 | 0.360 (32) | 0.521 | 69% | 0.433 (32) | 0.598 | 73% |

In classification the picture is different. On Wisesight Sentiment all models with *k* ≥ 16 lie between 0.412 and 0.428 macro-F1. On prachathai-67k FlyVec with *k* = 32 has the highest mean of all models (0.484), level with fastText (0.483) and word2vec (0.480) and above binarized word2vec (0.475) and GloVe (0.462). Micro-F1 gives the same order: 0.597 for FlyVec, 0.596 for fastText, 0.594 for word2vec, 0.590 for binarized word2vec and 0.587 for GloVe.

![Spearman ρ against the hash length *k* at *w* = 11. Error bars are the standard deviation over three seeds; horizontal lines are the dense models.](figures/similarity_vs_k.png){full width=160}

Table 4 tests these differences. The tests use a second, independent training run of all models with the same settings. FlyVec is deterministic for a given seed and reproduced its scores exactly. The means of the dense baselines changed by at most 0.004 and those of binarized word2vec by up to 0.016, which shows that the seed has to be part of the test.

Three results stand out. First, at the same hash length FlyVec and binarized word2vec do not differ significantly in word similarity for any *k*. The largest gaps are +0.155 on TH-WordSim-353 at *k* = 8 in favour of FlyVec and −0.095 on TH-SimLex-999 at *k* = 32 against it. Their intervals exclude zero and their unadjusted p-values are 0.020 and 0.012, but they do not pass the adjustment for 12 comparisons, so they are the differences most worth testing again with more seeds. Second, FlyVec is significantly worse than fastText on both similarity sets and than word2vec on TH-SimLex-999. Against word2vec on TH-WordSim-353 the adjusted p-values are 0.058 to 0.070, which 212 pairs cannot resolve, and against GloVe the difference is not significant on either set. Third, no model is significantly better than FlyVec in classification. None of the 12 comparisons on Wisesight Sentiment is significant. On prachathai-67k FlyVec is significantly better than GloVe at every *k* (by 0.015 to 0.019) and than binarized word2vec at *k* = 8 and 16 (by 0.022 and 0.020), and it differs from word2vec and fastText by at most 0.004, with intervals inside ±0.013. A non-significant difference is not proof of equality, but these intervals bound what the 24 times smaller code can cost in topic classification: about one point of macro-F1.

Table: FlyVec minus baseline at *w* = 11: difference of the means with its 95% multi-bootstrap interval. An asterisk marks a Holm-adjusted p-value below 0.05. {full size=7.5 widths=27,25,25,25,25}
| FlyVec vs. baseline | TH-SimLex-999 ρ | TH-WordSim-353 ρ | Wisesight macro-F1 | prachathai-67k macro-F1 |
|---|---|---|---|---|
| *k* = 8 vs. word2vec binary | +0.036 [−0.040, +0.109] | +0.155 [+0.023, +0.290] | +0.000 [−0.022, +0.023] | +0.022\* [+0.013, +0.032] |
| *k* = 8 vs. word2vec | −0.121\* [−0.194, −0.051] | −0.161 [−0.278, −0.043] | −0.015 [−0.036, +0.007] | −0.002 [−0.011, +0.007] |
| *k* = 8 vs. GloVe | −0.049 [−0.112, +0.014] | −0.065 [−0.181, +0.053] | +0.004 [−0.015, +0.028] | +0.015\* [+0.006, +0.024] |
| *k* = 8 vs. fastText | −0.157\* [−0.225, −0.087] | −0.220\* [−0.332, −0.103] | −0.008 [−0.033, +0.018] | −0.004 [−0.013, +0.004] |
| *k* = 16 vs. word2vec binary | −0.047 [−0.120, +0.031] | +0.049 [−0.077, +0.179] | +0.007 [−0.019, +0.034] | +0.020\* [+0.010, +0.030] |
| *k* = 16 vs. word2vec | −0.139\* [−0.208, −0.070] | −0.165 [−0.281, −0.042] | −0.001 [−0.020, +0.022] | +0.001 [−0.008, +0.009] |
| *k* = 16 vs. GloVe | −0.066 [−0.127, −0.004] | −0.068 [−0.185, +0.053] | +0.018 [−0.005, +0.044] | +0.018\* [+0.009, +0.027] |
| *k* = 16 vs. fastText | −0.174\* [−0.241, −0.108] | −0.223\* [−0.332, −0.107] | +0.006 [−0.021, +0.035] | −0.001 [−0.010, +0.007] |
| *k* = 32 vs. word2vec binary | −0.095 [−0.169, −0.022] | −0.060 [−0.172, +0.053] | +0.007 [−0.016, +0.027] | +0.008 [−0.004, +0.021] |
| *k* = 32 vs. word2vec | −0.152\* [−0.226, −0.080] | −0.153 [−0.258, −0.045] | −0.006 [−0.024, +0.010] | +0.001 [−0.008, +0.010] |
| *k* = 32 vs. GloVe | −0.079 [−0.143, −0.015] | −0.057 [−0.154, +0.047] | +0.013 [−0.006, +0.033] | +0.019\* [+0.009, +0.028] |
| *k* = 32 vs. fastText | −0.187\* [−0.258, −0.116] | −0.211\* [−0.314, −0.111] | +0.001 [−0.024, +0.025] | −0.001 [−0.010, +0.008] |

### Time Complexity

*Training.* For one window of *w* words FlyVec adds *w* weight columns over the *K* cells to find the winner and then changes one cell at *w* positions. This is O(*wK*) work, 4,400 additions at *w* = 11 and *K* = 400, and it does not depend on the size of the vocabulary. Skip-gram with *n* negative samples computes (*w* − 1)(*n* + 1) dot products of *d* values for every word, O(*wnd*), which is 18,000 multiplications at *n* = 5 and *d* = 300, and fastText repeats the update for every character n-gram of the word. GloVe makes one update of *d* values for each of the 10.6 million co-occurring pairs in every iteration and needs 50 iterations.

Table 5 gives the time measured with one CPU thread for every model. FlyVec trains in 4.5 minutes. That is 1.4 times faster than fastText and 4.3 times faster than GloVe, but 1.25 times slower than word2vec, whose skip-gram code in gensim is compiled and optimized while ours is written in NumPy. In training time FlyVec is thus in the same range as the skip-gram models and not faster, in spite of doing less arithmetic per window.

Table: Training time on one CPU thread (mean ± standard deviation over three seeds; binarized word2vec uses the word2vec model) and median time per operation at use time. {full}
| Model | Training (min) | × FlyVec | Stored per word | Pair similarity (ns) | 10 nearest words (µs) | Classify a text (µs) |
|---|---|---|---|---|---|---|
| FlyVec | 4.5 ± 0.2 | 1.0 | 400 bits | 71.4 | 523.0 | 23.8 |
| word2vec binary | 3.6 ± 0.3 | 0.8 | 300 bits | 42.9 | 365.7 | 22.1 |
| word2vec | 3.6 ± 0.3 | 0.8 | 300 float32 | 413.3 | 1184.6 | 20.8 |
| GloVe | 19.2 ± 0.5 | 4.3 | 300 float32 | 407.5 | 1178.3 | 20.3 |
| fastText | 6.2 ± 0.1 | 1.4 | 300 float32 | 431.0 | 1078.5 | 24.6 |

*Use time.* A FlyVec code takes 50 bytes, 24 times less than a dense vector, so the codes of all 20,000 words fit in 1 MB instead of 23 MB. Comparing two words takes 71 ns by counting shared bits, against 413 ns for the dot product of two word2vec vectors, which is 5.8 times faster. Finding the 10 nearest words among 20,000 takes 0.52 ms against 1.18 ms, 2.3 times faster. The 300-bit codes of binarized word2vec are faster still because they are shorter. Binary codes can in addition be indexed for sub-linear search in Hamming space [27], which was not used here. Classifying a text costs 20 to 25 µs with every model, because looking up and averaging the word vectors dominates. The advantage of FlyVec therefore lies in memory and in comparing and searching vectors, the operation that semantic search repeats most often, and not in training time (Figure 4).

![Median time of one operation at use time on one CPU thread: binary codes (black) against 300-dimensional float vectors (grey).](figures/timing.png){width=82}

### Exploratory Data Analysis

Three further analyses reuse the same models to find where FlyVec is strong and where it is weak.

*Rare words.* Word frequency is known to shape the quality of an embedding [28], and rare words are hard for every method that learns one vector per word [29]. The 743 pairs of TH-SimLex-999 were split into three groups of equal size by the corpus count of the rarer word of each pair (Figure 5). For frequent words FlyVec with *k* = 16 reaches ρ = 0.573, which is 92% of word2vec (0.623), level with GloVe (0.576) and above binarized word2vec (0.478). In the rare and middle groups it drops to 0.298 and 0.277, about 70% and 50% of word2vec, and falls below binarized word2vec (0.391 and 0.419). FastText is the most robust on rare words (0.481). FlyVec thus represents words seen several hundred times well and loses most of its accuracy in the long tail.

![TH-SimLex-999 ρ by the corpus count of the rarer word of each pair (about 248 pairs per group, *w* = 11, three seeds).](figures/frequency.png){width=82}

*Out-of-vocabulary text.* In the Wisesight test set 12.1% of the tokens are outside the vocabulary. Table 6 splits the test texts by that share. FlyVec does not lose more than the dense models as the share grows: it is the best model for texts without unknown tokens (0.441) and stays within 0.035 of word2vec in every group. The subword vectors of fastText help when up to 20% of the tokens are unknown (0.389 and 0.397 against 0.360 and 0.377) and hurt above 20% (0.438 against 0.484), where the unknown tokens are mostly slang and misspellings whose character n-grams mislead.

Table: Wisesight macro-F1 by the share of out-of-vocabulary tokens in a text (number of test texts in brackets; mean of three seeds). {widths=30,13,13,13,13}
| Model | 0% (740) | 0–10% (524) | 10–20% (737) | >20% (660) |
|---|---|---|---|---|
| FlyVec *k* = 16 | 0.441 | 0.341 | 0.386 | 0.471 |
| word2vec binary *k* = 16 | 0.421 | 0.335 | 0.375 | 0.461 |
| word2vec | 0.435 | 0.376 | 0.381 | 0.481 |
| GloVe | 0.417 | 0.379 | 0.363 | 0.458 |
| fastText | 0.437 | 0.360 | 0.377 | 0.484 |
| fastText + subwords | 0.429 | 0.389 | 0.397 | 0.438 |

*Nearest words.* Table 7 lists the three nearest words of four query words. Word2vec returns words of the same kind as the query: other sports for football, other instruments for guitar. FlyVec returns words of the same topic: club and FA Cup for football, sing and band for guitar. For the less frequent query car its neighbours are unrelated. This agrees with the scores above. Topical relatedness is what a topic classifier needs, while TH-SimLex-999 rewards similarity in the strict sense.

Table: The three nearest words of four queries (seed 0, *w* = 11), with English meanings and the corpus count of the query. Ties are broken by word frequency. {widths=22,30,30}
| Query (meaning, count) | FlyVec *k* = 16 | word2vec |
|---|---|---|
| ฟุตบอล (football, 7,288) | สโมสร (club), อาร์เจนตินา (Argentina), เอฟเอคัพ (FA Cup) | สโมสร (club), ฟุตซอล (futsal), วอลเลย์บอล (volleyball) |
| มะเร็ง (cancer, 715) | โรค (disease), อักเสบ (inflamed), เซลล์ (cell) | โรคมะเร็ง (cancer, the disease), เต้านม (breast), ต่อมลูกหมาก (prostate) |
| กีตาร์ (guitar, 586) | ร้องเพลง (sing), วง (band), ดนตรี (music) | กีต้าร์ (guitar, other spelling), คีย์บอร์ด (keyboard), เพอร์คัสชั่น (percussion) |
| รถยนต์ (car, 1,095) | ที่สาม (third), จรวด (rocket), ปรับอากาศ (air-conditioned) | รถจักรยานยนต์ (motorcycle), suv (SUV), เมอร์เซเดส (Mercedes) |

## Discussion and Conclusion

### Discussion

*Why FlyVec is level in topics but behind in similarity.* A Kenyon cell wins for windows that share vocabulary, so after training each cell stands for a topic, and the code of a word records the topics in which the word occurs. Words of one topic share bits even when they are not similar in the strict sense, as Table 7 shows. Averaged over a news article, such codes separate topics as well as 300 real numbers do, which explains the result on prachathai-67k. TH-SimLex-999, which was built to separate similarity from relatedness [17], penalizes exactly this behaviour. The original work reports the same profile for English: close to GloVe on WordSim-353, far below word2vec on SimLex-999 and on rare words, and close to BERT on a topic classification task [12]. The profile therefore belongs to the method and not to the Thai language.

*Why rare words and long codes suffer.* Only the winning cell learns from a window, so a word that occurs a few dozen times moves very few weights. Skip-gram updates the vector of a word at each of its occurrences, and fastText also shares character n-grams between words [7]. The corpus has 10 million tokens, 600 times fewer than in the original work, and an exploratory count on one seed suggests that many words then have fewer responding cells than a long code needs, so the remaining bits are filled by weakly related cells. This is the most likely reason why FlyVec declines from *k* = 32 on while binarized word2vec keeps improving, and why its gap to word2vec is widest for rare words.

*Why GloVe is the weakest dense model.* GloVe fits the logarithm of co-occurrence counts, and its weighting function gives full weight only to pairs counted at least 100 times. In our corpus 84% of the 10.6 million pairs have a weighted count of 2 or less and only 0.3% reach 100, so the fit rests on noisy counts, and Thai segmentation errors that split or join compounds add to the noise. Levy et al. showed that differences of this size between embedding methods depend strongly on hyperparameters and corpus size [30]. We used the default values without tuning, so GloVe may be underestimated here.

*Why sentiment does not separate the models.* The mean of word vectors ignores word order and negation [31], and the training corpus is encyclopaedic while the test texts are social-media messages. Under these two limits every model lies between 0.41 and 0.43 macro-F1, and the choice of embedding makes no detectable difference.

*Observations specific to Thai.* About 26% of the pairs of TH-SimLex-999 and 40% of TH-WordSim-353 could not be used, mostly because a translated word became several tokens after segmentation or a compound was not among the 20,000 words. All models are scored on the remaining pairs, so the comparison is fair, but the absolute scores describe frequent single-token words. Subword vectors, the usual remedy for unknown words, helped only when unknown tokens were a small share of the text.

### Limitations and Future Work

The study has three seeds per model, one corpus of 10 million tokens and one tokenizer. The learning rate of FlyVec was selected on the same similarity test sets, because Thai has no separate validation set for word similarity, so its similarity scores at *w* = 11 may be slightly optimistic. Binarized word2vec has 300 bits against 400 for FlyVec, GloVe was run with default hyperparameters only, the timings compare a NumPy implementation with compiled libraries on one machine, and only static codes were evaluated, not the context-dependent codes that FlyVec can also produce for words with several meanings.

Future work will change the data first: the full Thai Wikipedia of 71 million tokens, news and social-media corpora, and an English corpus of the same size to separate the effect of the language from the effect of corpus size. In a preliminary run with one seed on the full Thai Wikipedia, the mean ρ of FlyVec on TH-SimLex-999 rose from 0.361 to 0.406, which has to be confirmed with several seeds and the baselines. Further steps are character n-grams in the input layer so that unknown words receive codes, context-dependent codes, training on several cores or a GPU, and a semantic search over Thai documents for retrieval-augmented and agentic systems, where the codes can be compared with Thai contextual models such as WangchanBERTa [32].

### Conclusion

FlyVec, a word embedding learned without backpropagation by a network modelled on the fruit fly brain, was trained and evaluated on Thai for the first time. With 400-bit codes of 50 bytes per word it reached 74% to 76% of the word similarity of word2vec and 89% of GloVe. At the same hash length it did not differ significantly from binarized word2vec, it was significantly behind word2vec and fastText on TH-SimLex-999, and in news topic classification it matched word2vec and fastText within about one point of macro-F1 and was significantly better than GloVe. Its codes are 24 times smaller than dense vectors and are compared 5.8 times faster, while its training time on one CPU thread lies between those of word2vec and fastText. In Thai, FlyVec is therefore a good choice when memory and comparison speed matter and the task depends on topic, such as routing or retrieving documents by subject, and a poor choice when fine distinctions between single words or rare words matter.

## References

[1] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao, "ReAct: Synergizing reasoning and acting in language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023.
[2] P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 9459–9474.
[3] V. Karpukhin *et al.*, "Dense passage retrieval for open-domain question answering," in *Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)*, 2020, pp. 6769–6781.
[4] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992.
[5] T. Mikolov, I. Sutskever, K. Chen, G. S. Corrado, and J. Dean, "Distributed representations of words and phrases and their compositionality," in *Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 26, 2013, pp. 3111–3119.
[6] J. Pennington, R. Socher, and C. D. Manning, "GloVe: Global vectors for word representation," in *Proc. EMNLP*, 2014, pp. 1532–1543.
[7] P. Bojanowski, E. Grave, A. Joulin, and T. Mikolov, "Enriching word vectors with subword information," *Trans. Assoc. Comput. Linguist.*, vol. 5, pp. 135–146, 2017.
[8] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. NAACL-HLT*, 2019, pp. 4171–4186.
[9] M. S. Charikar, "Similarity estimation techniques from rounding algorithms," in *Proc. 34th Annu. ACM Symp. Theory Comput. (STOC)*, 2002, pp. 380–388.
[10] Y. Gong and S. Lazebnik, "Iterative quantization: A Procrustean approach to learning binary codes," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2011, pp. 817–824.
[11] J. Tissier, C. Gravier, and A. Habrard, "Near-lossless binarization of word embeddings," in *Proc. AAAI Conf. Artif. Intell.*, vol. 33, 2019, pp. 7104–7111.
[12] Y. Liang, C. K. Ryali, B. Hoover, L. Grinberg, S. Navlakha, M. J. Zaki, and D. Krotov, "Can a fruit fly learn word embeddings?" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.
[13] S. Dasgupta, C. F. Stevens, and S. Navlakha, "A neural algorithm for a fundamental computing problem," *Science*, vol. 358, no. 6364, pp. 793–796, 2017.
[14] D. Krotov and J. J. Hopfield, "Unsupervised learning by competing hidden units," *Proc. Natl. Acad. Sci. USA*, vol. 116, no. 16, pp. 7723–7731, 2019.
[15] W. Phatthiyaphaibun *et al.*, "PyThaiNLP: Thai natural language processing in Python," in *Proc. 3rd Workshop for Natural Language Processing Open Source Software (NLP-OSS)*, 2023.
[16] S. Udomwatthawi, "Thai FlyVec: Source code and results," 2026. [Online]. Available: https://github.com/duckxy166/thai-flyvec
[17] F. Hill, R. Reichart, and A. Korhonen, "SimLex-999: Evaluating semantic models with (genuine) similarity estimation," *Comput. Linguist.*, vol. 41, no. 4, pp. 665–695, 2015.
[18] L. Finkelstein, E. Gabrilovich, Y. Matias, E. Rivlin, Z. Solan, G. Wolfman, and E. Ruppin, "Placing search in context: The concept revisited," *ACM Trans. Inf. Syst.*, vol. 20, no. 1, pp. 116–131, 2002.
[19] P. Netisopakul, G. Wohlgenannt, and A. Pulich, "Word similarity datasets for Thai: Construction and evaluation," *IEEE Access*, vol. 7, pp. 142907–142915, 2019.
[20] A. Suriyawongkul, E. Chuangsuwanich, P. Chormai, and C. Polpanumas, "PyThaiNLP/wisesight-sentiment: First release," Zenodo, 2019, doi: 10.5281/zenodo.3457447.
[21] PyThaiNLP, "prachathai-67k: News article corpus and multi-label text classification from prachathai.com," 2019. [Online]. Available: https://github.com/PyThaiNLP/prachathai-67k
[22] R. Řehůřek and P. Sojka, "Software framework for topic modelling with large corpora," in *Proc. LREC Workshop New Challenges for NLP Frameworks*, 2010, pp. 45–50.
[23] T. Sellam *et al.*, "The MultiBERTs: BERT reproductions for robustness analysis," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022.
[24] P. Koehn, "Statistical significance tests for machine translation evaluation," in *Proc. EMNLP*, 2004, pp. 388–395.
[25] S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.
[26] R. Dror, G. Baumer, S. Shlomov, and R. Reichart, "The hitchhiker's guide to testing statistical significance in natural language processing," in *Proc. 56th Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2018, pp. 1383–1392.
[27] M. Norouzi, A. Punjani, and D. J. Fleet, "Fast search in Hamming space with multi-index hashing," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2012, pp. 3108–3115.
[28] T. Schnabel, I. Labutov, D. Mimno, and T. Joachims, "Evaluation methods for unsupervised word embeddings," in *Proc. EMNLP*, 2015, pp. 298–307.
[29] M.-T. Luong, R. Socher, and C. D. Manning, "Better word representations with recursive neural networks for morphology," in *Proc. 17th Conf. Comput. Natural Lang. Learn. (CoNLL)*, 2013, pp. 104–113.
[30] O. Levy, Y. Goldberg, and I. Dagan, "Improving distributional similarity with lessons learned from word embeddings," *Trans. Assoc. Comput. Linguist.*, vol. 3, pp. 211–225, 2015.
[31] S. Arora, Y. Liang, and T. Ma, "A simple but tough-to-beat baseline for sentence embeddings," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2017.
[32] L. Lowphansirikul, C. Polpanumas, N. Jantrakulchai, and S. Nutanong, "WangchanBERTa: Pretraining transformer-based Thai language models," arXiv:2101.09635, 2021.
