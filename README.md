# HL-vs-NN

Reproducibility code for **Heuristic Learning vs. Neural Networks as Coding Agents Get Stronger**. Dengzhe Hou, Graduate School of Information Sciences, Tohoku University.

[Project website](https://dengzhe-hou.github.io/HL-vs-NN/) · [Full source code](https://github.com/dengzhe-hou/HL-vs-NN/tree/64dab956ff33674724a80e68eea9a9c86b79b56a) · [Protocol](https://github.com/dengzhe-hou/HL-vs-NN/blob/64dab956ff33674724a80e68eea9a9c86b79b56a/protocol/PROTOCOL.md) · [Official results](https://github.com/dengzhe-hou/HL-vs-NN/blob/64dab956ff33674724a80e68eea9a9c86b79b56a/results/MAIN.md) · [Source maps](https://github.com/dengzhe-hou/HL-vs-NN/tree/64dab956ff33674724a80e68eea9a9c86b79b56a/provenance)

The website compares five official test datasets and three development settings. Open [site/index.html](site/index.html) locally for the same comparison. The default branch contains the development snapshot. Use the full source code linked above for the official comparison.

The archive preserves unsuccessful attempts as well as scored programs. Two original, unscored text classifiers have syntax errors. See [historical_syntax_failures.json](historical_syntax_failures.json) for their paths and line numbers. Use the valid attempts in the candidate indexes for reruns.

## Recount development results

Download the [private prediction snapshot](https://huggingface.co/datasets/dengzhe-hou/HL-vs-NN-predictions/tree/bb2996f1b7f9dd16666af70f4595179e80e9607b) with your authenticated account. Run the commands below from that snapshot with Python 3 and NumPy. Leave `development_artifacts.zip` intact alongside `development_index.json`, `development_source_map.json`, `prepare_labels.py` and `reproduce.py`. The archive omits ground truth. Extracting it into this checkout cannot restore the analysis inputs.

### Prepare labels locally

Obtain the original datasets under their own terms. Follow [REPRODUCE.md](https://huggingface.co/datasets/dengzhe-hou/HL-vs-NN-predictions/blob/bb2996f1b7f9dd16666af70f4595179e80e9607b/REPRODUCE.md) for dataset order and class encoding. Use zero-based, one-dimensional integer NPY vectors. Never use official test labels for development. Replace `/private` with a private working directory outside both repositories.

Set numerical library threads to one for both workflows.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

If you already have labels in frozen partition order, put `feedback.npy` and `select.npy` under `/private/dev-labels/<dataset>/` for each of the five dataset IDs below and skip the loop. Otherwise, save each full development label vector in original protocol order as `/private/full-labels/<dataset>.npy`. Extract and encode these labels yourself. The helper slices by frozen indices without sorting, remapping classes or overwriting existing files.

```bash
for dataset in cifar10 cifar100 tabular text speech; do
  python prepare_labels.py --dataset "$dataset" --full-labels "/private/full-labels/$dataset.npy" --output /private/dev-labels
done
```

### Check predictions

```bash
python reproduce.py --labels /private/dev-labels --output /private/recount.json
```

This checks all 1,546 development files against the recorded counts and verifies single-example and shuffled predictions. The JSON compares historical and corrected CIFAR-10 V100 GPT-6.2 selections. Corrected R1+A scores are 4,772 neural and 4,326 non-neural out of 5,000, a gap of 8.92 percentage points. Selection scores may be optimistic because they also determined which programs were chosen.

### Restore the original analysis

For the full development analysis, obtain the [complete protocol checkout](https://github.com/dengzhe-hou/HL-vs-NN/tree/64dab956ff33674724a80e68eea9a9c86b79b56a) at that exact revision under `/private/full-protocol`. Run the prediction check separately, as restoration skips that check. Start in the prediction snapshot and choose a destination that does not yet exist.

```bash
python reproduce.py --labels /private/dev-labels --protocol /private/full-protocol --restore /private/restored-corrected
cd /private/restored-corrected
python analysis/recount.py
python analysis/recount_more.py
```

For the pre-repair version, run the restore command from the snapshot with `--historical` and a different new destination. Run the same two analysis scripts there. Keep local labels, the restored workspace and its outputs (`analysis/numbers.json`, `analysis/dev_hits.npz` and `analysis/results.json`) private. These steps require no training.

## Fit a classifier

Obtain source datasets under their own terms using `evaluate/download.sh`, then run `evaluate/prepare.py`. Downloads and training are separate user-run steps, not part of this private delivery validation.

```bash
python run_program.py --dataset tabular --route non_nn \
  --program programs/tabular/pilot/P0/non_nn/candidate.py --out out/tabular_p0
```

The default `--part dev` uses feedback and select sets. `--part test` is an explicit future test-scoring operation and has not been run in this delivery. Most image and speech programs require a suitable GPU. Programs execute in the scorer process. Source checks enforce research route rules, not process isolation. Hardware-dependent timed training may change outcomes.

## Contents

`programs/` contains generated code, candidate indexes and measured development metadata. `data/splits/` contains index lists, not source data. `evaluate/` contains source checks, evaluators and data preparation. `analysis/` contains development recounting and table/figure scripts. Sanitized attempt traces and per-example predictions are in the private dataset. Raw prompts, conversations, failure logs, internal notes, third-party raw data and paper/supplement materials are excluded from this delivery.

Project code and generated outputs, including development predictions, are licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** in `LICENSE`. Commercial use is permitted subject to its terms, including Section 2. This is a custom license, not standard MIT. Third-party data and dependencies retain their own terms. Keep this resource private. No Pages, Space or deployment has been configured by this package.
