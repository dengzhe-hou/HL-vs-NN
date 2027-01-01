# Approved missing-result record

The six logical cells below remain `final_failure` in `approved_counts.csv`. Their correct counts and accuracy are blank. Related route contrasts, endpoint changes and three-round means stay blank whenever they depend on these cells. None was replaced by zero or by an available-round mean.

| Dataset | Task | Logical cell | Fit share | Recorded failure |
|---|---|---|---:|---|
| CIFAR-10 | p005_1 | Round 1, GPT-6.2, NN, A | 1% | Cross-sample inference consistency |
| CIFAR-10 | p005_10 | Round 1, GPT-6.2, NN, A | 10% | Cross-sample inference consistency |
| CIFAR-10 | p012_1 | Round 2, GPT-6, NN, A | 1% | Cross-sample inference consistency |
| CIFAR-10 | p016_1 | Round 2, GPT-6.2, NN, A | 1% | Cross-sample inference consistency |
| CIFAR-10 | p016_10 | Round 2, GPT-6.2, NN, A | 10% | Cross-sample inference consistency |
| AG News | p021_1 | Round 2, GPT-6.3, Non-NN, A | 1% | Empty internal validation training chunk during fit |

These are approved summary descriptions from the official opening record and the independent Claude recount report. This worker did not read the failed official per-example arrays. The independent reviewer could verify failure logs and return codes, but did not find those six failed prediction artifacts in the sealed archive and could not recount their disagreement totals. All full-data main comparison cells were available. The two Covertype curve points initially expected later both arrived before opening and were included in the approved export.
