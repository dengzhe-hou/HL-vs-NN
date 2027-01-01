# Append-only result records

`approved_statistics.csv` is the approved five-domain official aggregate export. It contains 905 rows for R1, A (R1+A), fixed P0, automatic tuning and the registered data fractions. `approved_counts.csv` contains 420 logical score cells, including six failed cells with blank correct counts. Neither file contains raw inputs, per-example predictions, credentials or internal paths. Historical copies stay unchanged.

`ledger/approved-20270101.json` imports that export under study `frozen-20270101`, kind `formal_test`, split `test`. `python delivery.py summarize` exports the ledger as a CSV with context and explicit `reported`/`missing` status. `python delivery.py table` renders the A full-data endpoint changes as Markdown. It shows every round, the mean and both previously approved intervals. See [MAIN.md](MAIN.md).

To append an independently authorized new agent version, dataset or completed round, supply an aggregate CSV with this exact header. Use new dataset/model strings directly. Use an explicit endpoint-pair identifier in `model` for `change_pp` rows.

```csv
dataset,policy,model,fit_pct,metric,round,value,paired_lo,paired_hi,round_lo,round_hi
```

Allowed metrics are `nn_pct`, `non_nn_pct`, `nn_minus_non_nn_pp` and `change_pp`. Values and interval endpoints are percentages or percentage points as indicated by the metric. Allowed fit fractions are 1, 10 and 100. Rounds are 1, 2, 3, mean, or fixed for P0. A measured zero is `0`. A missing value or interval is an empty cell. The count table preserves failure status; [FAILURES.md](FAILURES.md) records the approved reasons. do not fabricate a correct count for failure. New-study failure details remain in the authorized local run record.

```bash
mkdir -p out
python delivery.py import --csv new_summary.csv --study approved-next-study \
  --source approved-local-recount --batch next-agent-round1 \
  --kind formal_test --split test
python delivery.py summarize > out/formal-results.csv
python delivery.py table > out/main-results.md
```

The first command appends one exclusive-create JSON batch. Duplicate study/kind/split/dataset/policy/model/share/metric/round identities are rejected before writing, including duplicates under a new batch name. It does not modify existing batches. Append individual completed rounds first and a mean only once all three exist. When any round is missing, the mean must be blank. A later completed replacement for an already imported missing row belongs to a separately identified study revision, retaining its mapping in the local record. Do not edit the earlier batch.

The importer checks finite numbers, interval pairs and the exact three-round arithmetic mean. It does not infer missing sample intervals from counts, pool datasets, or select programs. Only an approved local paired recount can supply sample intervals. Separate study IDs distinguish different protocols and revisions. Kind and split remain part of the identity and summary filter. The default summary includes only `formal_test` on `test`. Smoke uses `--kind smoke --split select`; development replay uses `--kind historical_replay --split select`. These remain separate even if other labels match.

To reproduce the initial import in a fresh local ledger without touching the historical one, use

```bash
python delivery.py import --csv results/approved_statistics.csv \
  --ledger out/reproduced-ledger --study frozen-20270101 \
  --source approved-opening-and-independent-recount --batch approved-20270101 \
  --kind formal_test --split test
```

A new batch is an aggregate data import, not evidence that a new model search was executed. The bundled formal rows were checked against the independent January 1 Claude recount. This worker compared 1,600 gap/change fields and checked 320 gap/endpoint arithmetic rows using aggregates only. The existing independent report also covers accuracy rows and original prediction recounts. This worker did not repeat those protected-data checks or independently verify the reviewer's actual runtime settings. See [aggregate_check.json](../evidence/aggregate_check.json) and the coordinator's private evidence record.
