# Design Document

Observer Agent: live genuine vs impostor inference from A2A telemetry.

## Overview

This feature turns the ablation study's cross-validation classifiers into saved models, trained
on a pool of Conditions and scenarios, and serves them live. It adds five pieces of work:

- **Harness `--continue-rejected`** (`fpv evaluate --backend a2a`): an opt-in flag that answers
  the Controller_Agent's `input-required` state by re-sending the same probe on the same task,
  so the Training_Pool holds second and third presentations.
- **Training_Data_Script** (`scripts/observer_training_data.sh`): runs the Harness for the new
  scenarios (seeds 43 and 44 on train, seed 42 on validation, `llm_routed` over the seed-42
  train labels and the validation labels) under R0, R1 and R2, and exports one features CSV per
  labels file into `data/labels/observer/`, plus an `inputs.txt` that records each CSV's
  Condition.
- **Model_Trainer** (`python -m fpv.observer train`): pools the Training_Inputs, checks them
  (version, header, test split, duplicate trial plans, subject disjointness), fits one model per
  Classifier and Tier_Set on all pooled rows and writes a Model_Bundle (model file + Manifest)
  per combination under `data/models/observer/`, with subject-grouped CV AUC, Holdout_AUC and the
  pool composition in the Manifest.
- **Observer_Agent** (`python -m fpv.agents.serve observer`): a new entry in the existing
  `serve` registry. It exposes the single skill `classify_attempt`, reads one live Run's
  telemetry, recomputes its feature row with the training code, and returns one Prediction per
  requested Classifier.
- **Observer_CLI** (`python -m fpv.agents.observer classify`) and **Observer_Parameters** on the
  Orchestrator `verify` tool: two clients of `classify_attempt`. The Orchestrator calls it after
  the Controller returns and reports the prediction separately from the pipeline's result.

The design's central constraint is **train/serve parity**: the vector the Observer_Agent feeds a
model at serve time must equal, element by element, the vector the Model_Trainer built from the
same Run's CSV row. Parity is bought by reusing the exact Feature_Reducer code on both sides
(`run_features`, the `reduce` hop-selection rule, `_num`, `tier_columns`) rather than
re-deriving features anywhere. The second constraint is **no double counting and no test-split
leakage** in the Training_Pool, enforced by the Model_Trainer's input checks.

### Research notes grounding the design

- **The models already exist only inside CV folds.** `telemetry_features.cv_auc` builds an L1
  logistic pipeline (`SimpleImputer(median, keep_empty_features=True)` -> `StandardScaler` ->
  `LogisticRegression(l1_ratio=1.0, solver="liblinear", C=1.0, random_state=seed)`) and
  `gb_auc` builds `HistGradientBoostingClassifier(random_state=seed)` with missing values mapped
  to -1.0. Neither returns a fitted estimator. The Model_Trainer must refit with the identical
  construction, so the estimator builders are **shared** between `cv_auc`/`gb_auc` and the
  trainer (see Components).
- **Subject grouping already spans the pool.** Both `cv_auc` and `gb_auc` group
  `StratifiedGroupKFold` folds by `str(r["subject"])`. Called on the pooled rows, every row of
  one subject, across Conditions, seeds, control modes and presentations, lands in one fold
  (Req 2.5) with no code change.
- **All-missing columns.** `cv_auc` zeroes columns that are all-NaN across the matrix before the
  median imputer (`X[:, np.all(np.isnan(X), axis=0)] = 0.0`). The imputer then learns a 0.0
  statistic for those columns, so a NaN at serve time imputes back to 0.0. `gb_auc` maps every
  NaN to -1.0 element-wise, which needs no training-set state. The Manifest therefore needs the
  ordered Feature_Columns but not the all-missing column list.
- **The CSV header is the column source of truth.** `tier_columns(header, tier)` selects
  `"{tier}__"`-prefixed columns and drops `oracle__status`. Today's export has 114 columns: 31
  `t1__`, 50 `t2__`, 13 `t3__`, 3 `oracle__`, 3 `cov__`, plus identifiers and the label columns.
  Adding `seed` to `LABEL_COLUMNS` (Req 9.8) makes it 115; `seed` has no tier prefix, so no
  Feature_Columns change and the ablation report is unaffected. The existing
  `features_ablation_R*.csv` lack `seed`, which is why the Training_Data_Script re-exports the
  existing `ablation_R*.jsonl` labels into `data/labels/observer/` instead of reusing those CSVs.
- **Existing harness paths.** `fpv evaluate --backend a2a` (`cli.cmd_evaluate_a2a` ->
  `arms.run_a2a`) builds a seeded plan with `build_arm_plan`, enrolls, and appends one label
  record per trial (with `split` and `seed`) before sending it. `--backend llm_routed`
  (`arms.run_llm_routed`) picks `per_arm` non-warm-up trials from an existing labels file and
  drives scripted ADK conversations; the Orchestrator's controller call carries that trial's
  `trial_id`, so `telemetry_features export --labels <same file>` joins both the `controller` and
  the `llm_routed` Runs to the same labels (Req 9.6). `join_labels` maps by `trial_id`, so several
  presentations of one trial each become one labeled row.
- **Known gap: the fixed `llm_routed.jsonl`.** `cmd_evaluate_a2a` writes conversation records to
  `args.labels.parent / "llm_routed.jsonl"` in append mode, so six per-Condition runs would mix
  into two files. These records are not training input (features come from telemetry joined to
  the labels file); they matter only for provenance. **Fix: the Training_Data_Script refuses to
  start if `data/labels/llm_routed.jsonl` or `data/labels/observer/llm_routed.jsonl` exists, and
  `mv`s the file to `data/labels/observer/<C>_<plan>.llm_routed.jsonl` right after each
  `llm_routed` run.** No Python change; the existing `llm_routed` behaviour stays as is.
- **Multiple presentations.** The Controller_Agent ends a `REJECTED_QUALITY`/`REJECTED_MINUTIAE`
  run `input-required` while the `contextId` has presentations left and `rejected` with
  `reason=presentation_limit` at `session.max_presentations` (3 in `configs/pipeline.v1.yaml`).
  The next presentation is a new message on the same task (`taskId` + `contextId`).
  `A2AClient.call` already takes `task_id` and `context_id`. Each presentation is its own
  controller hop, so `reduce` makes one row per presentation with `t2__presentation_no` 1, 2 or 3.
- **Fast telemetry lookup.** The store is append-only JSONL. A byte-level `mmap` scan for the
  quoted task ID across the `*.jsonl` files returned the ~14 relevant lines in **0.78 s** on the
  669 MB phase-2 store, inside the 5 s budget of Req 5.9. The new training runs grow the store
  (estimate: roughly 2-3x); the scan is linear, so expect ~2-3 s there. No index is added.
- **scikit-learn availability.** The host `.venv` has numpy but not scikit-learn; the
  `fpv-toolchain:phase1` image pins `scikit-learn==1.9.1`. The Model_Trainer and the
  Observer_Agent run in that image. Host unit tests that need a fitted model use
  `pytest.importorskip("sklearn")`, as `test_telemetry_features.py::test_cv_auc_*` does.
- **The serve framework is reusable as is.** `serve.build_app` already wires an AgentCard,
  `/healthz`, the JSON-RPC route and `TelemetryMiddleware` around a `StageExecutor` that
  dispatches on `metadata.skill`, including the telemetry writer that records the observer's own
  hop to `data/telemetry/observer.jsonl`.

### Runtime estimate for the training data

`scripts/side_channel_ablations.sh` takes about 2.6 h for three a2a runs, about 50 min per run at
300 per arm. The Training_Data_Script makes **9 a2a runs** (3 Conditions x {train seed 43, train
seed 44, validation seed 42}), about **7.5 h**, a little more with `--continue-rejected` re-sends
(each rejected trial adds up to two runs) and a little less for validation if its 90 subjects
cap some arms below 300. It adds **6 `llm_routed` runs** of 25 per arm, 600 scripted Gemini
conversations; at an unmeasured ~20-60 s each that is about **3-10 h** and costs model tokens.
The 12 exports each reduce the whole store (minutes each). Total: roughly **11-18 h**, run
unattended; the per-Condition restarts make a partial rerun impossible without moving the
finished labels files away.

## Architecture

```mermaid
flowchart LR
  subgraph data [Training data, Training_Data_Script, per Condition R0/R1/R2]
    H[fpv evaluate --backend a2a<br/>--continue-rejected<br/>train s43, s44; validation s42] --> L[(data/labels/observer/*.jsonl)]
    EX[(data/labels/ablation_R*.jsonl<br/>existing, seed 42 train)] --> LR
    L --> LR[fpv evaluate --backend llm_routed]
    LR --> ST
    H --> ST[(data/telemetry)]
    ST --> E[telemetry_features export<br/>per labels file]
    L --> E
    EX --> E
    E --> CSV[(data/labels/observer/features_*.csv<br/>+ inputs.txt CONDITION CSV)]
  end
  subgraph offline [Training, fpv-toolchain image]
    CSV --> TR[Model_Trainer<br/>python -m fpv.observer train]
    TR --> MB[(data/models/observer/&lt;fs&gt;/&lt;classifier&gt;/&lt;tier_set&gt;/<br/>model.joblib + manifest.json)]
  end
  subgraph live [Live, a2a network]
    OP[Operator] -->|ADK prompt| ORCH[Orchestrator verify tool]
    ORCH -->|enroll/verify| CTRL[Controller_Agent]
    CTRL --> STORE[(data/telemetry/*.jsonl + blobs)]
    ORCH -->|classify_attempt<br/>task_id,tiers,classifiers| OBS[Observer_Agent]
    CLI[Observer_CLI<br/>python -m fpv.agents.observer classify] -->|classify_attempt| OBS
    STORE -->|read| OBS
    MB -->|read-only, loaded at startup| OBS
    OBS -->|Classification| ORCH
    OBS -->|Classification| CLI
  end
```

Trust boundary: the Observer_Agent reads only `data/telemetry` and `data/models`. `data/models`
is mounted read-only; `data/telemetry` is mounted read-write only so the existing writer can
append `observer.jsonl` (Req 6.2, 6.3). It never reads `data/labels`, `data/a2a` or
`data/orchestrator` (none is mounted), and sends no A2A message to any other agent (Req 4.5,
4.6). Its input is the task ID, the Tiers and the Classifiers only; the verification decision,
score and match field never reach it (Req 4.4).

## Components and Interfaces

### Shared estimator builders in `fpv.telemetry_features` (small refactor)

To make "the same pipeline as the experiments" a code fact rather than a copy, factor the two
estimator constructions and the two matrix builds out of `cv_auc` and `gb_auc` and reuse them in
both the CV functions and the trainer:

```python
def logistic_estimator(seed: int = 0):
    """SimpleImputer(median, keep_empty_features) -> StandardScaler -> L1 LogisticRegression."""
    ...  # exactly today's make_pipeline(...) body from cv_auc

def gb_estimator(seed: int = 0):
    return HistGradientBoostingClassifier(random_state=seed)

def row_vector(row, cols, classifier):
    """[_num(row[c]) ...]; gradient_boosting: NaN -> -1.0. Used at train and at serve."""

def design_matrix(rows, cols, classifier):
    """Stack row_vector; logistic only: then zero columns that are all-NaN over `rows` (fit-time rule)."""
    ...  # the two np array builds that cv_auc / gb_auc already do
```

The parity vector of Req 3.3 is `row_vector` on both sides; the logistic all-missing rule is a
fit-time matrix step whose effect at serve time is reproduced by the imputer's 0.0 statistic.

`cv_auc` and `gb_auc` keep their signatures and behaviour (they call the helpers), so the
ablation report and the existing tests are unaffected.

### Export `seed` column — `fpv.telemetry_features`

`LABEL_COLUMNS` gains `"seed"` (Req 9.8). `join_labels` already copies every `LABEL_COLUMNS` key
from the label record, and every `run_a2a` label record carries `seed`. `seed` is an
Excluded_Column (no tier prefix). Tests that pin the header length are updated.

### Harness `--continue-rejected` — `fpv/cli.py`, `fpv/arms.py`

`fpv evaluate` gains `--continue-rejected` (`store_true`, default off), passed by
`cmd_evaluate_a2a` as `run_a2a(..., continue_rejected=args.continue_rejected)`. The `llm_routed`
backend ignores it. Inside `run_a2a.send`, the only change:

```python
task = await client.call(p, meta)
state, payload = result_payload(task)
n = 1
# shortcut: bounded by max_presentations in case the controller's in-memory counter was reset
# mid-task; the controller itself ends the task `rejected` at that limit.
while continue_rejected and state == "input-required" and n < conf.max_presentations:
    task = await client.call(p, meta, task_id=task.id, context_id=task.context_id)
    state, payload = result_payload(task)
    n += 1
```

The re-sent message has the same sample payload `p` and the same metadata (`skill`,
`control_mode`, `trial_id`, `warmup`) on the first presentation's `taskId` and `contextId`
(Req 9.9). One label record is written per trial, before the first send, as today; every
presentation's controller hop is joined to it by `trial_id`. `counts` records the final state.
Without the flag the loop body never runs and the messages are byte-identical to today's
(Req 9.10). The `input-required` comparison uses the state string `result_payload` returns.

### Training_Data_Script — `scripts/observer_training_data.sh`

Copies the structure of `scripts/side_channel_ablations.sh` (Req 9.1): `set -euo pipefail`, run
from the repo root, the same `git diff --quiet HEAD -- src configs docker docker-compose.yml`
and image `GIT_COMMIT == HEAD` provenance checks, `mkdir -p data/labels/observer` before Docker
creates it as root, and the same `run` pattern that exports `FPV_PAD_BYTES` and
`FPV_MATCHER_MIN_LATENCY_MS` and runs `docker compose up -d --wait` per Condition.

```bash
O=data/labels/observer
SEEDS=${OBSERVER_EXTRA_SEEDS:-"43 44"}  LLM_PER_ARM=${OBSERVER_LLM_PER_ARM:-25}
# refuse to overwrite: every new labels file, and both fixed llm_routed.jsonl paths
ev() { docker compose run --rm -T --no-deps harness fpv evaluate "$@"; }
cond() {  # name pad matcher_min
  export FPV_PAD_BYTES=$2 FPV_MATCHER_MIN_LATENCY_MS=$3; docker compose up -d --wait
  for s in $SEEDS; do
    ev --backend a2a --split train --seed $s --per-arm 300 --continue-rejected --labels $O/$1_train_s$s.jsonl
  done
  ev --backend a2a --split validation --seed 42 --per-arm 300 --continue-rejected --labels $O/$1_validation_s42.jsonl
  ev --backend llm_routed --per-arm $LLM_PER_ARM --labels data/labels/ablation_$1.jsonl
  mv data/labels/llm_routed.jsonl $O/$1_train_s42.llm_routed.jsonl
  ev --backend llm_routed --per-arm $LLM_PER_ARM --labels $O/$1_validation_s42.jsonl
  mv $O/llm_routed.jsonl $O/$1_validation_s42.llm_routed.jsonl
}
cond R0 0 0; cond R1 8192 0; cond R2 8192 1000
# reset to R0 settings, then export one CSV per labels file and record its Condition
for C in R0 R1 R2; do for plan in train_s42 train_s43 train_s44 validation_s42; do
  labels=$O/${C}_$plan.jsonl; [[ $plan == train_s42 ]] && labels=data/labels/ablation_$C.jsonl
  ... telemetry_features export --labels $labels --out $O/features_${C}_$plan.csv
  echo "$C $O/features_${C}_$plan.csv" >> $O/inputs.txt
done; done
```

The `llm_routed` runs use the default `--seed` (`evaluation.seed`, 42) for trial picking. The
`llm_routed` run over `ablation_<C>.jsonl` happens while the agents run under Condition C, so its
rows carry C's padding and latency floor (Req 9.4). The script writes only under
`data/labels/observer/` and the temporary `data/labels/llm_routed.jsonl`, which it moves away at
once, so existing labels and CSVs stay unchanged (Req 9.7). The script uses only `train` and
`validation` (Req 9.5). The 12 Training_Inputs are: per Condition, `train_s42` (existing
`controller` Runs + new `llm_routed` Runs), `train_s43`, `train_s44` (`controller`, with
re-presentations), `validation_s42` (`controller` with re-presentations + `llm_routed`).
`inputs.txt` is written last, so a crashed run leaves no inputs file and the trainer default fails
loudly instead of training on part of the data.

### Model_Trainer — `fpv/observer.py`, `train` subcommand

Interface: `python -m fpv.observer train [--input CONDITION CSV]... [--seed N]`. Without
`--input`, it reads the `CONDITION CSV` lines of `data/labels/observer/inputs.txt` (Req 2.9).
`--seed` defaults to 0, as `cv_auc`, `gb_auc` and the ablation report do.

```
inputs = [(condition, path, header, rows)] read with csv.DictReader
for each input:                                                  # all checks before any fit
    feature_set_version of every row == FEATURE_SET_VERSION      # Req 2.11
    header has genuine, subject, split, seed; header == first header   # Req 2.12
    no row with split == "test"                                  # Req 2.14
for each pair of inputs: their {(condition, split, seed) of controller rows} are disjoint  # Req 2.15
pool = [row | {"condition": condition} for every input row
        if control_mode in {controller, llm_routed} and arm in {A,B,C,C'} and split in {train, validation}]  # Req 2.1
pool has both classes and all four arms                          # Req 2.13
subjects(split=train) ∩ subjects(split=validation) == ∅          # Req 2.16
y = [int(r["genuine"] == "True") for r in pool]
for tier_set in seven non-empty subsets of {t1,t2,t3}:           # Req 1.2
    cols = ordered dedup union of tier_columns(header, t) for t in tier_set    # Req 1.1, 1.4
    for classifier in (logistic, gradient_boosting):
        cv = cv_auc(pool, y, cols, seed) | gb_auc(pool, y, cols, seed)          # Req 2.5
        hold = fit on split=train rows, predict_proba on split=validation rows: overall and per
               (condition, control_mode, presentation group) with row counts  # Req 2.6
        model = build(classifier, seed).fit(design_matrix(pool, cols, classifier), y)  # Req 2.2-2.4, 2.7
        shift = control-mode shift metrics if "t1" in tier_set   # Req 6.7(e)
        write model.joblib, then manifest.json with model_sha256  # Req 2.8
```

Every failed check exits with status 1 and a message naming the Training_Input path (both paths
for the duplicate check), the versions, the column, the class or arm, or the subject.

- **Presentation group** is `"1"` when `_num(t2__presentation_no) == 1`, `">1"` when above 1, and
  `"missing"` when empty (a Run that errored before the controller set an outcome).
- **Holdout_AUC** uses `roc_auc_score`; a group with one class has an undefined AUC and is
  recorded as `null` with its row count. The holdout fit uses the same `design_matrix`, so the
  logistic all-missing rule is computed on the train rows only.
- **Control-mode shift** (for Tier_Sets holding `t1`): copy every pool row, lower
  `t1__ctrl_req_bytes` by 30, `t1__stage_req_bytes` by `30 * t2__hops` and each
  `t1__<skill>_req_bytes_sum` by `30 * t2__n_<skill>` (30 bytes per hop), score both with the
  final model, and record `flip_fraction` (share of rows whose `p_genuine >= 0.5` changes) and
  `mean_abs_dp`. The README quotes these per Model_ID (Req 6.7 e). The `t2__` counts come from
  the full CSV row, so the shift is defined even for `t1`-only Tier_Sets.
- **Bundle layout** (Req 2.8): `data/models/observer/<feature_set_version>/<classifier>/<tier_set_name>/`
  holding `model.joblib` and `manifest.json`. `tier_set_name` joins the Tiers in `t1,t2,t3`
  order with `+`. Model_ID is `<classifier>-<tier_set_name>-<fs>`.
- **Serialisation** uses `joblib.dump` (bundled with scikit-learn). Determinism (Req 2.10):
  liblinear and `HistGradientBoostingClassifier` are deterministic under a fixed
  `random_state`, and the pool is built in input order then file row order, so two runs on the
  same inputs and seed give identical `predict_proba` on every pool row. `.gitignore` gains
  `data/models/` (Req 2.17).

### Observer_Agent — `observer` entry in `fpv.agents.serve`

`AGENTS` gains `AgentSpec("observer", "...", {"classify_attempt": "..."})`. `make_app` gains an
`observer` branch that builds the handler set from `observer_handlers(...)` and calls the
existing `build_app` with a `Health` object that flips ready only after every Model_Bundle is
loaded (Req 5.10). No LLM is imported anywhere in this path (Req 5.12).

**Model loading at startup.** Walk `data/models/observer/<FEATURE_SET_VERSION>/`; for each
bundle load the Manifest, then refuse the bundle and log a warning if its `feature_set_version`
differs from `FEATURE_SET_VERSION` (Req 3.4), its `sklearn_version` differs from the installed
`sklearn.__version__` (Req 3.5), or the model file's sha256 differs from the Manifest's
`model_sha256` (Req 3.6). Surviving bundles go into a dict keyed by
`(classifier, tier_set_name)`. If none load, the agent still starts, logs that no models are
loaded, and answers every request with `model_unavailable` (Req 6.4).

**`classify_attempt` handler.** Input is a Classify_Request data part. The handler, in order:

1. Reject with `invalid_input` if the data part holds any key other than `task_id`, `tiers`,
   `classifiers` (Req 4.2), or if `tiers`/`classifiers` are empty, out of domain or hold a
   duplicate (Req 5.5, 5.6). `oracle` in `tiers` is out of domain.
2. Resolve the Tier_Set name and the ordered Feature_Columns from the Manifest.
3. For each requested Classifier, fail with `model_unavailable` naming the missing Model_ID if
   its bundle for this Tier_Set is not loaded (Req 5.7).
4. Find the Run: scan the Telemetry_Store for the most recent (largest `t_start_ns`) non-warm-up
   Controller `verify` server hop with this `task_id`; if absent 10 s after the request arrived,
   fail with `telemetry_not_found` (Req 5.8). With several presentations on one task this picks
   the last one (Req 5.2).
5. Select the stage hops with the **same rule as `reduce`**: `agent in STAGE_ROLES`, not
   `warmup`, `parent_task_id == task_id`, start inside the controller hop's
   `[t_start_ns, t_end_ns]`. Compute the row with `run_features(ctrl, inside, blobs)` (Req 3.1).
6. For each Classifier build the input vector with `row_vector(row, cols, classifier)`
   (Req 3.2, 4.3) and take `model.predict_proba([x])[0, 1]` as `p_genuine`. The column-wide
   all-missing rule is not applied to a single row (it would zero every NaN); the fitted imputer
   replaces a NaN with its learned statistic, which is 0.0 for the columns that were all-missing
   at fit. `prediction` is `genuine` if `p_genuine >= 0.5` else `impostor` (Req 5.4).
7. End `completed` with the Classification as an artifact, one Prediction per requested
   Classifier in request order (Req 5.3).

The handler runs inside the existing `StageExecutor`, which ends tasks `rejected` / `failed`
with an error-code data part via `codec.encode_error`. `codec.ErrorCode` gains
`model_unavailable` and `telemetry_not_found`; `invalid_input` already exists.

**Telemetry lookup — `fpv/observer.py` helper.**

```python
def read_run(telemetry: Path, task_id: str, *, deadline_s: float = 10.0) -> tuple[dict, list[dict]] | None:
    # byte-scan each *.jsonl for b'"<task_id>"'; JSON-decode only matching lines; retry until
    # a non-warm-up controller verify server hop for task_id appears or the deadline passes.
```

The scan applies the `read_hops` filtering (`kind=="hop"`, `side=="server"`,
`rpc_method=="SendMessage"`) only to lines that already contain the task ID. Observer hop
records never carry a Controller task's ID as `task_id` or `parent_task_id`, and `reduce` only
takes `controller` and `STAGE_ROLES` hops, so adding `observer.jsonl` to the store does not
change any feature row (Req 5.11).

### Observer_CLI — `fpv/agents/observer.py`, `classify` subcommand

`python -m fpv.agents.observer classify TASK_ID --tiers t1 [t2 ...] --classifiers logistic
[gradient_boosting]`, parsed with `argparse` under `prog="python -m fpv.agents.observer"`, the
same shape as `fpv.agents.client.main` (Req 8.1). Tiers are accepted case-insensitively and sent
lowercase (Req 8.2). `--classifiers` defaults to `[gradient_boosting]`. The CLI validates locally before
sending, with the validator shared with the Observer_Agent and `before_tool` (Req 8.3, 8.4):
empty, out-of-domain (including `oracle`) or duplicate prints `invalid_input` naming the bad
value and exits nonzero with no message sent. Valid input sends one Classify_Request holding only
`task_id`, `tiers`, `classifiers` through `A2AClient` to `FPV_OBSERVER_URL` (default
`http://observer:8080/`, Req 8.5). On `completed` it prints per Prediction the classifier,
prediction, `p_genuine` to three decimals, `model_id` and `cv_auc`, exit 0 (Req 8.6). On
`rejected`/`failed` it prints the agent's error code and message, exit nonzero (Req 8.7); on no
answer within 30 s it prints `observer_unavailable`, exit nonzero (Req 8.8). It takes no
decision/score/label argument, reads no file under `data/labels`, `data/a2a`,
`data/orchestrator` (Req 8.9), and sends nothing to the Controller (Req 8.10). The module
imports the shared helpers from `fpv/observer.py`.

### Orchestrator Observer_Parameters

The `verify` tool signature gains `observer: bool = False`,
`observer_tiers: list[str] | None = None`, `observer_classifiers: list[str] | None = None`
(default `[gradient_boosting]`, Req 7.1). The tool docstring documents them for the model, and
`INSTRUCTION` is extended to set `observer` true only when the operator's message asks for it and
to read tiers/classifiers from that message (Req 7.2).

```mermaid
sequenceDiagram
  participant M as Gemini model
  participant BT as before_tool
  participant V as verify tool
  participant C as Controller_Agent
  participant O as Observer_Agent
  M->>BT: verify(..., observer=true, observer_tiers, observer_classifiers)
  BT->>BT: validate claim + observer_tiers/classifiers
  alt invalid observer args
    BT-->>M: guardrail_block (no Controller call)
  else valid
    BT->>V: proceed
    V->>C: same message parts + metadata as always
    C-->>V: pipeline result (status, score, ...)
    V->>O: classify_attempt{task_id, observer_tiers, observer_classifiers}
    O-->>V: Classification or error
    V-->>M: {status, message, score, threshold, observer: Observer_Report}
  end
```

- `before_tool` validates `observer_tiers`/`observer_classifiers` with the shared validator and
  blocks with `guardrail_block` **before** any Controller message when `observer` is true and
  they are invalid (Req 7.5, 7.6). The observer arguments are popped from `args` before
  `_present` builds the payload, so the Controller message parts and metadata are unchanged
  whatever the Observer_Parameters (Req 7.3).
- When `observer` is false the tool calls no Observer_Agent and returns the same keys as before
  (Req 7.4).
- When `observer` is true and the Controller `verify` returned, the tool sends one
  Classify_Request holding only the Controller task ID and the requested tiers/classifiers to
  `FPV_OBSERVER_URL` (default `http://observer:8080/`, Req 7.7, 6.5) through the existing
  `A2AClient`. The task ID is the Controller task recorded in `CTL_TASK`/the returned task.
- The Classification goes under the response `observer` key (Observer_Report), separate from
  `status`, `message`, `score`, `threshold` (Req 7.8). On observer error or no answer within
  30 s, the Observer_Report holds the error code (`observer_unavailable` when nothing arrives)
  and message, and the pipeline `status`/`message` are returned unchanged (Req 7.9).
- `INSTRUCTION` tells the model to report the pipeline result first, then the observer's
  prediction in a separate sentence naming per Prediction the classifier, the prediction,
  `p_genuine` to three decimals and the CV AUC (Req 7.10). `after_model` appends the
  Observer_Report of the same `verify` call to a substituted reply (Req 7.11); the report is
  stashed in `tool_context.state` by `after_tool`, beside the existing `LAST`.

### Deployment

A new compose service `observer`, reusing the `x-agent` anchor (toolchain image, `fpv` user,
`restart: unless-stopped`, `/healthz` healthcheck, `a2a` network only, Req 6.1):

```yaml
observer:
  <<: *agent
  command: ["python", "-m", "fpv.agents.serve", "observer"]
  volumes:
    - ./data/telemetry:/app/data/telemetry      # read-write: only observer.jsonl is written
    - ./data/models:/app/data/models:ro
    - ./src:/app/src:ro
    - ./configs:/app/configs:ro
```

`data/models` is read-only and `data/telemetry` read-write for the observer's own telemetry
(Req 6.2, 6.3). The Orchestrator service gains `FPV_OBSERVER_URL: http://observer:8080/`
(Req 6.5). Training runs as `docker compose run --rm -T --no-deps harness python -m fpv.observer
train`, which needs `data/models` writable in the harness service. The README documents the
Training_Data_Script command and its runtime, the training command, the start command, an
example ADK prompt, an example Observer_CLI command after `python -m fpv.agents.client verify`,
and the known limits of Req 6.6 and the control-mode shift of Req 6.7, quoting each Model_ID's
`flip_fraction` and `mean_abs_dp` from its Manifest (Req 6.6, 6.7, 8.11).

## Data Models

**Classify_Request** (data part, Req 4.1): `{"task_id": str, "tiers": [str], "classifiers":
[str]}`, exactly these three keys.

**Prediction**: `{"classifier": str, "model_id": str, "prediction": "genuine"|"impostor",
"p_genuine": float, "cv_auc": float}`.

**Classification** (artifact data part, Req 5.3): `{"task_id": str, "run_t_wall": str, "tiers":
[str], "feature_set_version": str, "predictions": [Prediction, ...]}`.

**Observer_Report** (Orchestrator `verify` response `observer` key): either the Classification or
`{"error_code": str, "error": str}`.

**inputs.txt** (`data/labels/observer/inputs.txt`): one `CONDITION CSV` line per Training_Input,
the same two values `--input` takes.

**Manifest** (`manifest.json`):

| Key | Content |
|---|---|
| `model_id`, `classifier`, `tier_set` (list), `tier_set_name` | identity |
| `feature_columns` | ordered Feature_Columns |
| `feature_set_version`, `pipeline_version`, `sklearn_version`, `seed` | provenance (`pipeline_version` from `fpv.config.pipeline_version()`) |
| `inputs` | list of `{path, condition, sha256}`, one per Training_Input |
| `model_sha256` | sha256 of `model.joblib` |
| `composition` | `rows`, and row counts `per_arm`, `per_class`, `per_condition`, `per_control_mode`, `per_presentation_no`, `per_split`, `per_seed`, plus `n_subjects` |
| `cv_auc` | subject-grouped 5-fold CV AUC on the pool |
| `holdout_auc` | `{auc, rows}` over all validation rows, and `groups`: list of `{condition, control_mode, presentation_group, auc, rows}` |
| `control_mode_shift` | `{flip_fraction, mean_abs_dp}`, only for Tier_Sets holding `t1` |

Composition keys are stringified (for example `per_presentation_no: {"1": n, "2": n, "3": n}`,
missing values under `""`).

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of
a system — essentially, a formal statement about what the system should do. Properties serve as
the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

Reflection: the column-selection criteria (1.1, 1.3, 1.4) merge into one property; the three pool
guards (2.14, 2.15, 2.16) share one shape ("exits before fitting iff the guard fires") and merge
into one; tier/classifier validation is one shared validator used by the agent, the CLI and
`before_tool`, so 5.5, 5.6, 7.5, 7.6, 8.2-8.4 merge into one; 9.9 and 9.10 are the two sides of
one flag and merge into one. The matrix-build criterion 2.4 is subsumed by parity.

### Property 1: Train/serve feature-vector parity

*For any* non-warm-up Run in a recorded Telemetry_Store (including second and third presentations
of one task), *for any* Tier_Set and *for any* Classifier, the input vector the Observer_Agent
builds from the Run equals, element by element with NaN equal to NaN, the vector the
Model_Trainer builds from the same Run's row in the CSV written by `telemetry_features export`.

**Validates: Requirements 2.4, 3.1, 3.2, 3.3**

### Property 2: Feature columns exclude every excluded column and equal the single-tier union

*For any* header and *for any* Tier_Set, the derived Feature_Columns contain no Excluded_Column
(no `oracle__`, `cov__`, identifier or label column, including `seed` and the in-memory
`condition` tag), and equal the duplicate-free union of the single-Tier sets' Feature_Columns in
`t1,t2,t3` order.

**Validates: Requirements 1.1, 1.3, 1.4**

### Property 3: p_genuine is invariant to the verification decision

*For any* recorded Run and *for any* Classifier, changing only the `status`, `score` or `match`
fields of the Controller response body leaves the Observer_Agent's `p_genuine` for that Run
unchanged.

**Validates: Requirements 4.3, 4.4**

### Property 4: The request-key whitelist rejects every extra key

*For any* Classify_Request data part that holds any key other than `task_id`, `tiers` and
`classifiers`, the Observer_Agent ends the task `rejected` with `invalid_input` and does not
classify.

**Validates: Requirements 4.1, 4.2**

### Property 5: Tier and classifier validation

*For any* `tiers` list and *for any* `classifiers` list, the shared validator accepts exactly
when `tiers`, lowercased, is a non-empty duplicate-free subset of {`t1`,`t2`,`t3`} and
`classifiers` is a non-empty duplicate-free subset of {`logistic`,`gradient_boosting`}; on
rejection the Observer_Agent answers `invalid_input`, the Observer_CLI exits nonzero having sent
no message, and `before_tool` blocks with `guardrail_block` before any Controller message.

**Validates: Requirements 5.5, 5.6, 7.5, 7.6, 8.2, 8.3, 8.4**

### Property 6: Prediction threshold and ordering

*For any* valid request, the predictions hold one entry per requested Classifier in the requested
order, and each entry's `prediction` is `genuine` exactly when its `p_genuine` is at least 0.5.

**Validates: Requirements 5.3, 5.4**

### Property 7: Training determinism

*For any* set of Training_Inputs and seed, two Model_Trainer runs produce Model_Bundles whose
`predict_proba` is identical on every Training_Pool row.

**Validates: Requirements 2.10**

### Property 8: Observer hops do not perturb feature rows

*For any* Telemetry_Store, the Feature_Reducer produces the same feature rows with and without
the Observer_Agent's own hop records present.

**Validates: Requirements 5.11**

### Property 9: Pool selection and Manifest composition

*For any* list of valid Training_Inputs, the Training_Pool is exactly the multiset of input rows
with `control_mode` in {`controller`,`llm_routed`}, arm in {A,B,C,C'} and `split` in
{`train`,`validation`}, each tagged with its input's Condition; every `composition` count in the
Manifest equals the count of that value over the pool rows, each count family sums to
`composition.rows`; and the `holdout_auc.groups` row counts sum to the number of validation-split
pool rows.

**Validates: Requirements 2.1, 2.6, 2.7**

### Property 10: Pool guards fire before any fit

*For any* list of Training_Inputs, the Model_Trainer exits nonzero before fitting any model, with
a message naming the offending input(s) or subject, exactly when some row has `split` equal to
`test`, or two inputs share a `(Condition, split, seed)` among their `controller` rows, or a
subject appears in both train-split and validation-split pool rows; otherwise none of these
guards fires.

**Validates: Requirements 2.14, 2.15, 2.16**

### Property 11: Controller message independent of Observer_Parameters

*For any* `verify` call arguments and *for any* valid Observer_Parameters, the message parts and
metadata the Orchestrator sends to the Controller_Agent equal those it sends for the same call
with `observer` false.

**Validates: Requirements 7.3**

### Property 12: `--continue-rejected` re-presents the same probe

*For any* trial and *for any* sequence of Controller states made of k `input-required` states
(k < `max_presentations`) followed by one other state, with `--continue-rejected` the Harness
sends k+1 messages with identical sample payload and metadata, the 2nd to (k+1)th on the first
response's `taskId` and `contextId`; without the flag it sends exactly one message, identical to
the first message with the flag.

**Validates: Requirements 9.9, 9.10**

## Error Handling

Error codes travel as the data part of a `rejected`/`failed` task via `codec.encode_error`, as
the stage agents already do. The Observer_Agent uses:

| Condition | Task state | error_code | Requirement |
|---|---|---|---|
| Extra request key, bad/empty/duplicate tiers or classifiers | rejected | `invalid_input` | 4.2, 5.5, 5.6 |
| Requested model not loaded for the Tier_Set | failed | `model_unavailable` (names the Model_ID) | 5.7 |
| No Controller `verify` hop for the task within 10 s | failed | `telemetry_not_found` | 5.8 |
| No Model_Bundle loaded at all | failed | `model_unavailable` | 6.4 |

Model_Trainer exits with status 1, before fitting, with a message naming the offending
Training_Input and value when: a `feature_set_version` differs (both versions named, Req 2.11);
`genuine`, `subject`, `split` or `seed` is missing or the header differs from the first input's
(column named, Req 2.12); the pool lacks a class or an arm (Req 2.13); a row has `split=test`
(Req 2.14); two inputs share a `controller` `(Condition, split, seed)` (both inputs named,
Req 2.15); a subject is in both splits (subject named, Req 2.16). A missing `inputs.txt` with no
`--input` exits 1 naming the path and the Training_Data_Script. At load time the Observer_Agent
refuses and logs any bundle with a mismatched feature-set version, scikit-learn version or model
sha256 (Req 3.4, 3.5, 3.6).

Training_Data_Script: exits 1 before any run on uncommitted changes, a stale image stamp, an
existing target labels file, or an existing `llm_routed.jsonl` in either location; `set -e`
stops it on the first failed Harness run, leaving finished labels files in place and no
`inputs.txt`.

Harness: with `--continue-rejected` the re-send loop stops at `max_presentations` even if the
Controller keeps answering `input-required`; the final state is counted as today.

Orchestrator: `before_tool` blocks invalid observer arguments with `guardrail_block` before any
Controller call (Req 7.5, 7.6); observer errors or a 30 s timeout put the error code
(`observer_unavailable` on no answer) in the Observer_Report and leave the pipeline result
unchanged (Req 7.9). Observer_CLI mirrors these codes (Req 8.7, 8.8). Telemetry capture stays
passive (`TelemetryWriter.safe`), so a write failure never breaks a classification.

## Testing Strategy

PBT applies: the feature-vector build, the tier-column derivation, pool selection and its
guards, the decision-independence of `p_genuine`, the request validation and the harness re-send
loop are pure or fakeable functions over a large structured input space, so the twelve
properties above are property-based tests. Model fitting, serving and the shell script are also
covered by example, integration and smoke tests.

**Property-based tests** (one test per property, Hypothesis, minimum 100 iterations
(`@settings(max_examples=100)`), each tagged
`# Feature: observer-agent, Property N: <text>`):

- Generators build synthetic hop records in the shape `test_telemetry_features.py` already uses
  (controller `verify` hop plus stage hops with matching `parent_task_id` inside the controller
  window), varying sizes, timings, skills, counts, presentation numbers and missing fields.
  Property 1 writes the same Runs to a Telemetry_Store (served path) and through
  `telemetry_features export` to a CSV (train path) and asserts vector equality. Property 3
  mutates only `status`/`score`/`match` and asserts equal `p_genuine`.
- Properties 9 and 10 generate small in-memory Training_Inputs (rows with random arm,
  `control_mode` including other values, `split` including `test`, `seed`, `subject`, Condition)
  and call the trainer's pooling and check functions directly, with the fit stubbed so the guard
  test can assert no fit happened. Property 9 also checks a written Manifest's `composition`.
- Property 11 reuses the `FakeClient`/monkeypatch pattern in `test_orchestrator.py`, capturing
  the Controller payload with and without generated Observer_Parameters.
- Property 12 drives `run_a2a` with a fake client that returns a generated state sequence and
  records each `call(payload, metadata, task_id, context_id)`.
- scikit-learn-dependent property tests (1, 3, 6, 7) use `pytest.importorskip("sklearn")` and
  tiny bundles fit on a small in-memory pool, so they stay fast. Properties 2, 4, 5, 8, 9, 10,
  11 and 12 run on the host without scikit-learn.

**Example / integration / smoke tests** (`live` marker where the compose agents are needed):

- Export header gains `seed` with the label's value (Req 9.8); existing header-length assertions
  updated.
- Shared builders: `cv_auc`/`gb_auc` return the same values as before the refactor on the
  existing fixtures.
- Model_Trainer writes 7 Tier_Sets x 2 Classifiers of bundles with complete Manifests; the
  Manifest `cv_auc` equals `cv_auc`/`gb_auc` on the pool; the saved model equals a fit on all pool
  rows; `--input` overrides `inputs.txt`; each error exit of Req 2.11-2.13 has one example.
- Observer_Agent AgentCard lists `classify_attempt`; `/healthz` is 503 until bundles load; load
  refuses a bundle with a mismatched version or sha256; a task with three presentations is
  classified on the last; error paths for missing model and missing telemetry.
- `classify_attempt` end-to-end on a recorded task returns a Classification within 5 s
  (integration, Req 5.9).
- Orchestrator: `observer=true` adds the Observer_Report and leaves `status` unchanged on observer
  error or timeout; `observer=false` returns the pre-feature keys; `after_model` appends the
  report.
- Observer_CLI output formatting and error-code printing, reusing the `client` test conventions.
- Training_Data_Script: `shellcheck`, and a dry run with `docker` and `git` stubbed on `PATH`
  that checks the refuse-to-overwrite and `llm_routed.jsonl` guards, the 9 a2a + 6 llm_routed
  command lines, the moves, and the 12 `inputs.txt` lines. The real run is a manual step
  (11-18 h).
- Compose config check: the observer service mounts `data/models` read-only and is on `a2a` only.

Property tests use `hypothesis` (added to `requirements-dev.txt`); the models reuse
scikit-learn, not a reimplementation.
