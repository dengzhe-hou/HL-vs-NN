# Source provenance

This source-only supplement starts from commit `94b3a80`. It maps all 420 frozen formal evaluation cells, including six failed cells, to the source bytes registered in the official opening index. Each dataset has 84 logical cells. The two later CIFAR rounds contribute 48 full-data R1/A cells. Automatic tuning contributes 30 full-data cells and 240 saved trial programs. No classifier was executed, fitted or scored during this reconstruction. Formal results and research claims are unchanged.

## Read the maps

| File | Coverage |
|---|---|
| `formal_cells.json` | 420 logical evaluations and their actual official-stage source |
| `selections.json` | 220 original frozen full-data selections before official-stage repair |
| `execution_aliases.json` | Shared logical labels registered under the same dataset and opening-index task |
| `official_repairs.json` | Three repaired programs, their selected predecessors and affected evaluation cells |
| `candidate_slots.json` | 720 original indexed candidate slots and 192 additional CIFAR round-2/3 slots |
| `archive_sources.json` | 970 existing source artifacts checked against the approved source package |
| `candidate_attempts.json` | 1,279 generation-source occurrences, including failures, repairs and superseded sources |
| `tuning_trials.json` | All 240 trials, saved parameters, return codes and 30 selected winners |
| `tuning_implementation.json` | Exact algorithm excerpt and the existing portable renderer's explicitly identified adaptation |
| `syntax_failures.json` | Two retained historical syntax failures |

Each `id` identifies a source occurrence in the coordinator's local evidence register. `source` is a relative repository path. `state=byte_equal` means a direct byte comparison with that occurrence's local source succeeded. Equal bytes reuse one repository file, including files already in the baseline. New distinct bytes are under `programs/recovered/`. There are 501 new candidate files. Their numeric directory names are storage identifiers and do not encode a model, slot, date or ordering of scientific results. The 420 cells reference 194 distinct source files across datasets. Different source occurrences can point to the same file.

Formal `label` values reproduce the approved count table's logical identifiers. They are not per-example target labels. `rep0`, `rep1` and `rep2` denote rounds 1, 2 and 3. Tuning labels and the `round` field in `tuning_trials.json` are zero-based. `round` in `candidate_attempts.json` and `candidate_slots.json` is one-based. The existing slot index's historical experiment names are preserved. Candidate versions retain `original`, `fixN`, `attempt_N` or their original archive names rather than silently renaming repairs. `selection_source` records the original selection. `source_changed_after_selection` records a byte change at the official stage, not a new selection decision.

There are 397 distinct dataset/task pairs for the 420 formal cells. Twenty-three extra logical aliases share those tasks. `execution_aliases.json` records that execution reuse only. Identical code in different tasks, datasets, routes or fitting fractions does not establish shared training or predictions. The 30 tuning winners use 23 dataset/task pairs and 22 distinct source files. Those two denominators describe different forms of reuse. The existing protocol's tuning reuse disclosure remains in force.

## Failures and repairs

The formal map preserves all six `final_failure` cells with their actual attempted source and blank scores in the unchanged approved table. It does not supply missing predictions or make those evaluations successful. CIFAR-10 p022 and CIFAR-100 p018/p029 have separate before/after source references. Their three official repairs affect six logical evaluation cells. The repaired versions were directly compared with their recorded repair source and the actual opening source. The original selected versions remain available. The unchanged AG News platform retry remains distinct from source repair.

The generation-source map records 943 runtime passes, 313 runtime failures and 13 static failures from existing structured audits. These are occurrence counts across historical and superseded pools, not independent candidate opportunities or a new failure-rate analysis. Ten occurrences remain `outcome_not_established`. A generator's successful API return is not treated as successful classifier evaluation. Missing audit evidence remains missing. The original candidate index separately supplies final validity for its 720 slots and retains 915 archived attempts attached to those slots. The other 55 archived artifacts are starts, pilot or auxiliary sources. Additional CIFAR slot records reference all 285 recovered generation attempts and do not infer a final valid version where the map lacks a verified final-slot decision.

All 240 tuning return-code files record zero and all 30 frozen selections match their chosen trial bytes. Local deterministic checks also matched every saved parameter proposal, fixed/search seed and rendered source byte against historical pure proposal/render functions, then checked each recorded select winner. These checks read existing structured development summaries, not prediction arrays. No trial was rerun. No tuning failure was found in these 240 saved trial records. This does not assert that no earlier platform event occurred.

The exact contiguous proposal/CIFAR-render excerpt is `programs/tuning_components/proposal.py`. Its file-writing and execution driver is omitted. `evaluate/tuning.py` already contains the domain spaces and renderer with one input path adapted to the packaged pilot P0 source tree. It is explicitly a portable derivative. The original launch, scheduling, admission and collection drivers are infrastructure-dependent and are excluded. These files establish saved source provenance, not an executable reconstruction of the private computing environment.

## Checks and limits

Run the offline package checks from the repository root with existing Python under the authorized CPU and memory limits.

```bash
python3 -m unittest discover -s tests -v
python3 analysis/test_main_rule.py
```

The source tests check all formal identities against the approved count table, source references and byte lengths, candidate slot coverage, tuning winners, official repair relations, execution aliases and the two historical syntax failures. They parse candidate syntax without importing candidates. Original-source byte comparisons require the coordinator's local evidence register and are separate from these portable checks.

All 420 registered official source occurrences and all 240 tuning sources were found and compared directly. This is complete coverage of that frozen source index, not proof that every model event, failed generation with no source file, hardware setting or platform retry has been reconstructed. Generation-source discovery is limited to identified historical generation trees and the approved archive. Ten attempt outcomes remain unverified. There was no new cross-model review under the instruction not to delegate.

No original inputs, per-example labels, predictions, raw logs, prompts, model responses, credentials, internal host paths or infrastructure receipts were added. The source scanner's initial email-pattern match on matrix multiplication was inspected and corrected before final packaging. No candidate bytes were redacted or changed. No actual sensitive candidate source was withheld after that correction. Local paths, commands, complete original-source mappings, scanner details, tests and remaining gaps stay in the external handoff and evidence directory. The receiver still owns private-branch push and remote readback. This package alone cannot recount official per-example results or reproduce the full historical search environment.
