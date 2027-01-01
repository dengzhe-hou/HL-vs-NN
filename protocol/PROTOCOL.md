# Frozen comparison protocol

This English specification records the approved experiment. `frozen.json` is its machine-readable companion. It does not authorize a new search, change the experiment, or choose a research claim. The offline delivery commands execute no coding model. New experiments require separate authorization and an external search driver.

## Matched routes and independent rounds

For every dataset, agent version and search round, both routes receive four independent rewrites of their own P0 (R1), followed by four diagnostic rewrites (A). Each agent version starts from P0, not the preceding version's output. The highest feedback correct count among valid R1 candidates determines the parent, with lower candidate index breaking ties. A receives P0, that parent and their permitted feedback diagnostics. R1 delivery is selected among R1. The main delivery, called A in the imported CSV and R1+A here, is selected among all eight candidates. Highest select correct count wins, with ties preferring R1 and then the lower index. Invalid candidates consume their slots. P0 and pilot programs do not enter this ranking.

Three rounds are independent coding searches with fixed data splits and fit seed 0. They are not three independent dataset samples. The same per-candidate 4,200 second fit wall limit, one CPU, one library thread, one GPU and 40 GiB PyTorch allocation ceiling apply to both routes. Reserve at least max(4 GiB, 10% of the device) and use the lower available limit. A complete within-round contrast uses the approved matching hardware. Record physical GPU model, platform, driver, software versions and any authorized move. A larger physical card can affect candidate branching even under the same allocator limit. Cross-round variation includes hardware differences.

Equal budget means equal candidate opportunities, repair allowance, information policy and evaluation limits. Actual tokens, elapsed time and successful fits can differ and must be reported, including failures. Historical generation requested medium effort, ordinary/default speed and zero tools. Actual runtime model, effort and speed lack independent receipts in parts of the archive. The reviewed frozen sources do not establish a common numerical generation token cap. Do not invent one. A new adapter must preserve the authorized request settings and separately record requested and observed model/version, effort, speed, tokens and cost.

## Development and test separation

The fixed splits and counts are in `frozen.json` and the existing `data/splits/` files. CIFAR uses 40,000 fit, 5,000 feedback and 5,000 select images. Covertype uses the first 15,120 source rows split into 11,340 fit and two sets of 1,890. AG News groups normalized title plus description before the frozen training split. Speech excludes background audio and uses the official validation speaker groups for feedback and select. Preserve exact row order and indices.

Fit sees only its fitting inputs and labels. Feedback chooses the parent and supplies permitted diagnostics. Select is hidden from the agent and used only by the delivery selector. Selection estimates can be optimistic. Official testing begins only after every required delivery for that dataset is frozen. Test accuracy, labels, per-example correctness and inputs must never reach generation, repair or selection. Retain the local originals, attempts, configurations, indices, predictions and failure logs. The private delivery exports only approved aggregate official results, not official per-example predictions or third-party raw inputs.

A no-argument `Classifier` implements `fit(X_train, y_train, seed)` and `predict(X)`. Return one known integer class per input, independently of other examples. Both routes prohibit external data, pretrained parameters, networking and prediction caches. Representations trained solely inside the current fit are allowed. Non-neural methods prohibit neural layers and gradient descent on differentiable parameters. Statistical linear algebra, discrete tree boosting and dual SVM coordinate solving remain allowed. Existing source/runtime audits implement cooperative research checks. They do not prove complete isolation.

## Failures and checks

Score integer Top-1 correct counts over all evaluation rows. Batch, singleton and shuffled predictions must agree exactly. Covertype official accuracy uses all 565,892 rows, while singleton consistency uses the fixed 10,000-row PCG64 sample with seed 20261231. All other official datasets use full singleton checks. A 10,000-row consistency subset is not the scoring denominator and cannot rule out disagreements elsewhere.

The frozen image and domain evaluators first make the whole-batch prediction, then time singleton predictions. On **feedback only**, after the first 100 singleton calls, they synchronize the device and reject the candidate if that elapsed prefix exceeds 30 seconds. Exactly 30 seconds passes this gate. It applies to both routes and to development candidate checks, including tuning through the inherited evaluators. It is not a new 30-second deadline for every 100 rows, the whole partition, select or official test. A partition shorter than 100 rows never reaches this gate. Batch/singleton/shuffle equality still applies separately, as do the fit limit and the documented official Covertype singleton subset. A candidate failing this gate consumes its opportunity under the existing failure/repair rules.

Keep failed slots and missing counts as missing, never zero. Do not average two available rounds in place of three. A comparison needs both routes; endpoint change needs both endpoint gaps. A three-round mean or interval is missing if any required round is unavailable. Keep the reason and attempted resource use in the local run record. The approved count table preserves six failed small-data evaluations. [The failure and repair disclosure](../results/FAILURES.md) also records three official-stage program repairs and one unchanged platform retry.

Routine candidate repairs were limited to two, with errors and code but no official scoring information. Before official opening, a separately approved extra repair covered all 13 search slots still failing after two repairs. It did not change fixed parents or existing descendants. This historical exception is not a new default. Platform failures may be retried unchanged under existing authorization. Official program failures follow the frozen two-repair rule, passing all development checks before test rerun. Small-data program failures remain unscored and unrepaired. If a full-data program is validly repaired, its 1% and 10% curves use that version. Preserve old results and replacement mappings.

## Metrics, endpoints and intervals

For matched rows, gap = 100 × (NN correct − Non-NN correct) / total, in percentage points. Positive means NN leads. Endpoint change in each round = gap(GPT-6.3) − gap(GPT-6). GPT-6.2 describes the intermediate version. Average the three unrounded round changes arithmetically. A negative change reduces the signed neural advantage even when non-neural methods already lead. Do not substitute absolute gaps or relative percentage change.

The author’s later frozen e6940 wording rule supersedes the earlier sign-only wording. If both endpoint mean gaps have absolute value strictly below 1 pp, say close to tied. Otherwise describe whether the initially leading side’s advantage decreased. An initial exact tie outside that threshold remains for the author to decide. List all three changes, and identify any round whose direction opposes the mean. Neither interval changes this wording rule. Do not infer statistical significance or stable reduction from three searches.

The sample-resampling 95% interval pairs the same test row across routes, endpoint versions and rounds. For a three-round mean, sum each row’s integer contributions across rounds before resampling and divide by three. Use 10,000 multinomial draws over the integer contribution histogram with NumPy PCG64 seed 0, separately initialized for each interval, and the 2.5th and 97.5th percentiles. This is paired row bootstrap sampling implemented through its exact histogram distribution. It reflects test-sample variation conditional on the programs, not variability of new coding searches.

The between-round 95% interval is mean ± 4.303 × sample standard deviation / √3, with ddof 1 and two degrees of freedom. Only three rounds support it and it assumes an approximate normal distribution. It measures round variation, including search, fitting and hardware effects, conditional on the fixed split. Never estimate paired sample intervals from aggregate correct counts alone. This delivery preserves the previously approved endpoints and checks them against the independent aggregate recount.

The frozen e6596 reporting instruction additionally retains three scales. For accuracy fractions n (neural) and h (non-neural), report 100(n − h), the error ratio (1 − h)/(1 − n), and log(n/(1 − n)) − log(h/(1 − h)). Calculate each scale and endpoint difference within each round before taking the three-round mean. Ratios and log-odds are dimensionless and must not be labeled percentage points. Undefined ratios or log-odds at boundary accuracies must be identified rather than replaced by finite values. These scales supplement the approved primary metric and e6940 wording rule.

On the delivered full-data aggregates, the three endpoint-mean change directions agree for every dataset under both A and R1. Within rounds they can differ. CIFAR-10 A round 3 has decreasing percentage-point gap but increasing error ratio and log-odds gap. CIFAR-100 A rounds 1 and 3, and R1 round 3, have decreasing percentage-point and log-odds gaps but increasing error ratio. Keep these dataset/round qualifications when discussing scale dependence. The supplemental scales are not new importer metric names.

## Domain-specific interpretation

Report all five datasets separately and never pool them into one score. CIFAR, balanced Covertype development versus imbalanced official rows, grouped news text and speaker-split speech differ in data, class count, starting program and compute behavior. Speech search used H100 while official evaluation used A100. The CPU smoke uses 16 fit rows per class and 64 select rows with unchanged P0 programs and a 60 second fit limit. Its purpose is interface verification. It cannot replace a full-data fit, a new coding search, or an official result.

The 1% and 10% curves use frozen nested, stratified subsets of fit with seed 0, retaining original order, full class coverage and unchanged programs. The original automatic tuning comparison has eight trials per route and round with its preregistered discrete search space, not an agent search. Its existing aggregate rows remain under `policy=tuning`; P0 is `policy=p0`. Neither substitutes for the main A comparison.

Official evaluation deduplicated identical source bytes within dataset, route, fitting subset and seed. The following tuning rounds share one fitted model and one prediction artifact, rather than independent refits. Round numbers below are 1-based.

| Dataset | Route | Shared rounds |
|---|---|---|
| CIFAR-100 | NN | 1, 2 |
| CIFAR-100 | Non-NN | 1, 3 |
| Covertype | NN | 2, 3 |
| AG News | NN | 1, 3 |
| AG News | Non-NN | 1, 3 |
| Speech Commands v2 | NN | 1, 3 |
| Speech Commands v2 | Non-NN | 1, 2 |

The tuning rows and existing three-round intervals are retained unchanged. Repeated contributions are not independent fitting replicates. Their intervals must not be interpreted as uncertainty from three independent fits.

Under frozen e6644, a multilevel encoder remains non-neural when it meets the non-neural prohibition on neural layers and gradient descent on differentiable parameters. Report a separate single-layer control using the original candidate pool and select/tie rules, keeping the originally selected NN program and selecting the best eligible non-neural program. Count the maximum sequential local encoding stages actually used. Parallel scales/dictionaries, handcrafted features, pooling, normalization, PCA/whitening and the final classifier do not add levels. Locally encoded responses fed into another local encoder add a level. Whole-sample classifier-score stacking is annotated separately and does not add an encoding level. For tabular/text/speech, the frozen extension also retains zero-encoding methods with the single-layer control. List eligible and valid candidate counts. If no eligible program exists, report unavailable without borrowing another policy's candidates. Ambiguous single-versus-multilayer cases require both classifications. This records the existing control rule, not a new control run or an official single-layer result supplied by this delivery.

## Adding an agent or dataset

Create a separately authorized run manifest containing a unique study ID, exact agent version and observed configuration, dataset and split identity, round 1/2/3, route, candidate slot, parent and delivery decisions, resources, costs, and failure/replacement references. Use the same P0, eight opportunities, fit seed, timing and information boundaries for a new agent comparison. Freeze any new dataset-specific starting programs and splits with the author before generation. Retain protected inputs and predictions locally. A dataset addition is a new authorized specification, not permission to silently change the five-domain protocol.

An external trusted evaluation/recount process exports only the CSV schema in `results/README.md`. Import with a new batch name. The importer accepts new model and dataset strings and verifies missing means and duplicate identities. It does not perform generation, certify research authorization, or derive sample intervals from aggregates. Keep development replay, smoke and formal-test records in separate kinds and splits.

## Source record

This translation was checked read-only against the project SPEC, the image repeated-search FROZEN_PLAN, the domain FROZEN sections and subsequent decisions, the extras preregistration (e6537, e6545, e6596, e6633, e6644 and authorized repair amendments), and the independent official recount specification (e6940/e6944). The approved official opening was January 1, 2027 at 13:39:25 JST. The independent Claude report subsequently confirmed the main and statistics summaries. Local evidence locations are supplied to the coordinator outside the distributable repository. No paper or claim was edited.

The subsequent source-only supplement maps all 420 frozen evaluation cells to their actual registered source, retains original selections and official repairs, and records candidate and tuning provenance in [the source guide](../provenance/README.md). It changes no protocol setting, score, split, experiment or claim. Saved source availability does not replace the protected execution and recount artifacts.
