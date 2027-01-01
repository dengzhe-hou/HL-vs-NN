# Approved official endpoint changes

Policy A (R1+A), full fitting data. Change = GPT-6.3 neural-minus-non-neural gap minus GPT-6 gap, in percentage points. Both intervals are 95%. Domains remain separate.

| Study | Dataset | Endpoint change | Round 1 | Round 2 | Round 3 | Mean | Sample 95% | Between-round 95% |
|---|---|---|---:|---:|---:|---:|---|---|
| frozen-20270101 | cifar10 | 6.3-6 | -9.760 | -8.550 | -5.470 | -7.927 | [-8.520, -7.337] | [-13.422, -2.432] |
| frozen-20270101 | cifar100 | 6.3-6 | -7.090 | -11.630 | -5.140 | -7.953 | [-8.673, -7.230] | [-16.226, +0.320] |
| frozen-20270101 | speech | 6.3-6 | -10.486 | -7.442 | -7.342 | -8.423 | [-8.896, -7.957] | [-12.863, -3.984] |
| frozen-20270101 | tabular | 6.3-6 | +1.844 | +3.689 | +5.268 | +3.600 | [+3.518, +3.681] | [-0.657, +7.858] |
| frozen-20270101 | text | 6.3-6 | -0.132 | +0.066 | +0.724 | +0.219 | [-0.118, +0.548] | [-0.893, +1.332] |

AG News round 1 is −0.132 pp, opposite to its positive mean. These numbers do not by themselves establish statistical significance or stable improvement. Endpoint gaps and all agent versions are available in `approved_statistics.csv`. See the frozen wording rule in the protocol and the interval definitions before interpreting the changes.
