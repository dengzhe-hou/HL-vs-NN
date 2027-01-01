# HL-vs-NN

Private reproducibility code for **Heuristic Learning vs. Neural Networks as Coding Agents Get Stronger**, Dengzhe Hou, Tohoku University. Keep this resource private. The project uses the MIT + NO CLAUDE License (MITNC-1.0) in [LICENSE](LICENSE), with commercial use permitted subject to its terms, including Section 2. Third-party data and dependencies keep their own terms.

The [English protocol](protocol/PROTOCOL.md) and [frozen configuration](protocol/frozen.json) describe the matched comparison without launching experiments. [Five-domain official results](results/MAIN.md) use only approved aggregate numbers checked against the independent recount. [Import instructions](results/README.md) support new agent versions, datasets and independent rounds without overwriting history. Gap always means neural minus non-neural accuracy in percentage points. Endpoint change is the newer gap minus the older gap. Domains are reported separately.

## One-command CPU check

Use the existing local Python environment with NumPy, PyTorch, torchvision and scikit-learn. The historical package requirements are in `requirements.txt`; observed versions are in `VALIDATION_ENVIRONMENT.json`. No installation, download or model request is performed by these commands. On Linux with user systemd and local user-manager access through `--machine=<user>@.host`, run from this checkout

```bash
bash tools/cpu.sh smoke --data-root "$HL_DEV_DATA" --out out/smoke-001
```

`HL_DEV_DATA` must point to an authorized local directory containing prepared Covertype development inputs `tabular.npy` (float32, 15,120 × 54) and `tabular_y.npy` (integer labels 0–6). Keep inputs outside Git. Set `HL_PYTHON` to the existing interpreter if needed and `HL_CPU` to an admitted CPU (default 0). The wrapper enforces one CPU quota, one CPU affinity, 3 GiB RAM, zero swap and one thread per numerical library, and hides GPUs. If user systemd is unavailable, arrange equivalent hard limits before running; the wrapper stops on failure.

This command fits both unchanged tabular P0 candidates, using the first 16 fit rows of each class under the frozen fit indices, then evaluates the same 64-row select prefix. Each fit has a 60 second limit. It saves candidate copies, subset indices, batch/single/shuffle predictions, metrics, route fit/prediction times and the signed gap in a fresh output directory. It independently recounts each prediction file. `cost.json` records observed wall/CPU time, RSS, effective hard limits and zero model calls. Reusing an output directory fails rather than overwriting it.

**Real-data CPU smoke passed.** The authorized local prepared arrays were checked against the original Covertype development prefix and frozen split. Both unchanged candidates fitted 112 development rows and evaluated the same 64 select rows. NN scored **13/64 (20.3125%)**, Non-NN **12/64 (18.75%)**, giving **+1.5625 pp** neural minus non-neural. The service took **3.021 s wall**, **2.983 s CPU**, and **611.3 MiB peak memory**, with zero swap, GPUs, model/API calls or paid cost. The measured Python command phase took 2.231 s. These are bounded development smoke results, excluded from the formal result ledger. No official test rows were read. See [validation evidence](evidence/VALIDATION.md) and [the measured summary](evidence/smoke_real_summary.json).

## Replay existing development predictions

The assigned private development archive is sufficient for a low-cost, measured two-route historical recount without fitting

```bash
bash tools/cpu.sh replay --archive "$HL_DEV_ARCHIVE" --out out/replay-001
```

Point `HL_DEV_ARCHIVE` to the authorized local `development_artifacts.zip`. The command reads both tabular P0 select predictions directly from the archive, checks labels, recorded counts, singleton and shuffled agreement, and prints neural minus non-neural gap. The observed historical counts are 1,555 versus 1,627 out of 1,890, giving **−3.810 pp**. Measured replay cost was approximately 0.05 s inside Python and 0.10 s for the controlled service, with 18.6 MiB service peak memory in the final-wrapper rerun recorded in the evidence. Cost depends on the host and caches.

Smoke fits existing candidates on a small development subset. Historical replay checks already saved predictions. Neither generates code or measures a new coding agent. A formal new-agent search requires all fixed candidate opportunities, independent rounds, hardware, information boundaries, failures and official-test isolation in the protocol, with separate authorization and recorded actual cost. No new official evaluation or model search was run here.

## Results and extension

```bash
mkdir -p out
python delivery.py table
python delivery.py summarize > out/formal-results.csv
python delivery.py import --csv new_summary.csv --study approved-next-study \
  --source approved-local-recount --batch next-agent-round1 \
  --kind formal_test --split test
```

The ledger is append-only. Formal test, smoke and historical replay records use different kinds and splits. Missing rounds remain missing and do not become zero or a two-round mean. New agent/model and dataset identifiers are accepted without changing historical rows. The importer checks arithmetic and record identity; it does not run experiments or infer sample intervals from aggregate scores. See [the schema and append rules](results/README.md).

## Existing artifacts

`programs/` now includes the saved candidate, final-delivery, official-repair and tuning sources mapped in [the source provenance guide](provenance/README.md). Direct byte comparisons with the frozen official opening index cover **all 420 formal evaluation cells**, including the six failed cells, **all 48 CIFAR round-2/3 full-data R1/A cells**, and **all 30 automatic-tuning delivery cells**. The supplement preserves all 240 saved tuning trials, original selected versions and the three official repair versions. Equal source bytes reuse repository files. Shared execution aliases are recorded separately from code equality.

The source maps also retain failed and superseded candidate attempts. Ten generation-source outcomes remain unverified from existing structured audits. Complete source coverage of the opening index does not establish that every source-less generation event, platform retry or private execution dependency has been reconstructed. The checkout supports source inspection and offline mapping checks, aggregate import, arithmetic checks and table regeneration, plus the previously documented bounded smoke and authorized development replay. It cannot independently repeat the full historical searches or official per-example recounts without the excluded environment, protected inputs and predictions. Official aggregates retain their original recount provenance. No new experiment or result was produced by this source supplement.

`data/splits/` contains indices rather than source data. The existing evaluators and candidate execution entry points are unchanged. The new source tests parse candidate syntax and verify package mappings without importing candidates. Run `python3 -m unittest discover -s tests -v` under the authorized resource limits. Most image and speech candidates require suitable separately authorized hardware for actual fitting.

The private development archive supplies predictions for the existing `analysis/recount.py` and `analysis/recount_more.py` scripts. Development selection results can be optimistic. Two historical unscored text candidates retain syntax errors as recorded in [historical_syntax_failures.json](historical_syntax_failures.json). Use valid attempts from the candidate indexes. No candidate source was modified.

`site/index.html` is the pre-existing local development-only comparison page and is not an official-result view. It was not edited or deployed. Official per-example predictions, raw third-party inputs, prompts, credentials and internal host paths are not added to this delivery. The receiving coordinator owns remote push, privacy readback and independent review.
