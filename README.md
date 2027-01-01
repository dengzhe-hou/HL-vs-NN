# HL-vs-NN

Reproducibility code for **Heuristic Learning vs. Neural Networks as Coding Agents Get Stronger**. Dengzhe Hou, Tohoku University.

Open [site/index.html](site/index.html) locally in a browser to compare five official test datasets and three development settings. No server or build step is required. The official comparison uses three searches per dataset. See the [protocol and results](https://github.com/dengzhe-hou/HL-vs-NN/tree/64dab956ff33674724a80e68eea9a9c86b79b56a) and the [private dataset](https://huggingface.co/datasets/dengzhe-hou/HL-vs-NN-predictions). The development section displays the counts for 5,000 selection examples per setting.

The archive preserves unsuccessful attempts as well as scored programs. Two original, unscored text classifiers have syntax errors. See [historical_syntax_failures.json](historical_syntax_failures.json) for their paths and line numbers. Use the valid attempts in the candidate indexes for reruns.

## Recount development results

Use Python 3.11 or newer. For CPU recounting install NumPy and Matplotlib. For fitting, see `requirements.txt`. Those are the candidate package's existing pins, not an environment lock. Exact observed package versions from this delivery's checks are in `VALIDATION_ENVIRONMENT.json`.

Use the [private dataset card](https://huggingface.co/datasets/dengzhe-hou/HL-vs-NN-predictions) for the prediction-only archive and recount instructions. Supply the labels locally from the original datasets. The historical analysis scripts in this checkout expect local labels. The [complete protocol source maps](https://github.com/dengzhe-hou/HL-vs-NN/tree/64dab956ff33674724a80e68eea9a9c86b79b56a/provenance) cover all searches, tuning and repairs. This site branch retains an earlier code snapshot.

For CIFAR-10 V100, the repaired GPT-6.2 non-neural selection scored 4,326/5,000 against 4,772/5,000 for the neural program. The gap is 8.92 percentage points. The earlier 3,787/5,000 and 19.70 points describe the pre-repair snapshot. The GPT-6 to GPT-6.3 change remains −7.42 points. Development results reuse the selection split and may be optimistic.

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
