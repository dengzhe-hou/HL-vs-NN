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

## Official-stage repairs and platform retry

Three unique full-data programs each failed cross-sample consistency once and were repaired once by their original coding model. Their failed attempts were unscored. Each repair passed development revalidation and official rerun. Development changes were recorded without reselecting deliveries. These are additional to the six unresolved small-data failures above.

| Dataset | Program | Model / route | Delivered cells using repaired version | Failed program attempts | Repairs |
|---|---|---|---|---:|---:|
| CIFAR-10 | p022 | GPT-6 / NN | Round 3 R1 and A at 100%; A at 1% and 10% | 1 | 1 |
| CIFAR-100 | p018 | GPT-6.2 / NN | Round 2 R1 at 100% | 1 | 1 |
| CIFAR-100 | p029 | GPT-6.2 / NN | Round 3 R1 at 100% | 1 | 1 |

Thus official-stage program failures/repairs among these recovered programs total 1/1 for GPT-6 NN and 2/2 for GPT-6.2 NN. These are counts of unique programs, not aliases or data-fraction cells, and are not a total of all search-stage failures. The successful count rows remain `passed`; this table supplies the repair mapping without changing the frozen count export or its schema. All three repaired official source versions and their original selected predecessors are now mapped in [the source supplement](../provenance/README.md). The frozen result rows are unchanged.

AG News p017_100 separately passed after one unchanged platform retry. Thread-library initialization had triggered a file-access guard. Preloading the existing thread controller as in development resolved it without changing the candidate, data, seed, limits or checks. It is a platform retry, not a program repair. Local provenance was checked against the official opening index, repair decisions and recount record. No additional protected artifacts are included here.
