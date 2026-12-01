# Observer agent: full training pipeline

How to generate the observer's training data, train its models and serve them (spec
[.kiro/specs/observer-agent/](../.kiro/specs/observer-agent/), tasks 15 and 16). All commands run
from the repository root.

The run is long and costs money. It takes about 11-18 h unattended: 9 `a2a` runs (about 7.5 h),
6 `llm_routed` runs of 100 scripted Gemini conversations each at the default 25 per arm (about
3-10 h, billed to your Google Cloud project), and 12 feature exports. These are the spec's
estimates, not measured times.

## 1. Prerequisites

| Need | Why | Set up in |
|---|---|---|
| Docker with Compose v2 | Every step runs in the `fpv-toolchain:phase1` and `fpv-orchestrator:phase2` containers | [src/fpv/README.md, Prerequisites](../src/fpv/README.md#prerequisites) |
| Host venv `.venv` (Python 3.12+, `requirements-dev.txt`) | Only for the dataset download/split and the host unit tests. The training itself needs no host Python: scikit-learn is in the container only | [src/fpv/README.md, section 1](../src/fpv/README.md#1-get-and-split-the-dataset-host) |
| `data/raw/`, `data/processed/dataset_splits.csv`, `data/quality_reports/duplicate_exclusions.csv` | The harness reads probes and the train/validation split | [src/fpv/README.md, section 1](../src/fpv/README.md#1-get-and-split-the-dataset-host) |
| `data/labels/ablation_R0.jsonl`, `ablation_R1.jsonl`, `ablation_R2.jsonl` and their telemetry in `data/telemetry/` | The seed-42 train plan of each condition is reused, not rerun. The script refuses to start without these files | `scripts/side_channel_ablations.sh` ([section 8](../src/fpv/README.md#side-channel-ablations-padding-constant-time-matcher), about 2.6 h) |
| Google Cloud ADC and `GOOGLE_CLOUD_PROJECT` / `GOOGLE_CLOUD_LOCATION` in `.env` | The `llm_routed` runs go through the orchestrator (Gemini on Vertex AI) | `gcloud auth application-default login`, [Orchestrator](../src/fpv/README.md#orchestrator-adk--gemini-for-live-demos) |
| `FPV_IMAGE_DIGEST` and `FPV_ORCHESTRATOR_DIGEST` in `.env`, current after the last rebuild | Recorded on every telemetry hop. A stale or missing value also makes Compose recreate the agents | [section 8, Start, stop, logs](../src/fpv/README.md#start-stop-logs) |
| About 5 GB free disk | New telemetry, labels and the controller store grow with each run | |

## 2. Commit and rebuild

The script refuses to start if `src`, `configs`, `docker` or `docker-compose.yml` have uncommitted
changes, or if the image's `GIT_COMMIT` differs from `HEAD`:

```bash
git status                                         # commit everything first
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose --profile toolchain build
docker compose run --rm fpv fpv doctor             # pipeline_version shows HEAD, no .dirty
# replace the FPV_IMAGE_DIGEST line in .env with:
docker image inspect -f '{{.Id}}' fpv-toolchain:phase1
docker compose up -d --wait                        # every agent (healthy), including observer and orchestrator
```

The orchestrator image does not need a rebuild for code changes: `src/` is bind-mounted into it.

## 3. Preflight (a few minutes, a few Gemini calls)

Check that the orchestrator reaches Gemini before committing to an 11-18 h run. Use a small fresh
`a2a` run for this, not a copy of `ablation_<C>.jsonl`: the export joins telemetry to labels by
trial ID, so preflight runs on the ablation trial IDs would leak into the training CSVs. This writes
labels only under the scratch directory `data/labels/preflight/`:

```bash
mkdir -p data/labels/preflight
docker compose run --rm -T --no-deps harness fpv evaluate --backend a2a --split validation \
    --subjects 10 --per-arm 10 --labels data/labels/preflight/a2a.jsonl      # the first 20 trials are warm-up
docker compose run --rm -T --no-deps harness fpv evaluate --backend llm_routed --split validation \
    --per-arm 1 --labels data/labels/preflight/a2a.jsonl
# n/n llm_routed trials, then counts per (arm, status) with no "no_result"
```

## 4. Generate the training data

```bash
caffeinate -dims nohup scripts/observer_training_data.sh </dev/null > data/labels/observer_training.log 2>&1 &
tail -f data/labels/observer_training.log          # "== R0 ... start", "== R0 done", ..., "== all done"
```

- `caffeinate` (macOS) keeps the machine awake. Keep Docker Desktop running and the lid open or on power.
- `</dev/null` is required: with the terminal as stdin, `docker compose` touches the TTY when a run
  exits and the shell stops the background job (state `T` in `ps`) after the first seed.
- Per condition (R0 none, R1 `FPV_PAD_BYTES=8192`, R2 R1 plus `FPV_MATCHER_MIN_LATENCY_MS=1000`) the
  script restarts the agents and runs `a2a` train seeds 43 and 44 and validation seed 42 (300 per arm,
  `--continue-rejected`), then `llm_routed` over the seed-42 train labels and the validation labels.
- Overrides: `OBSERVER_EXTRA_SEEDS="43 44"` (train seeds) and `OBSERVER_LLM_PER_ARM=25` (Gemini
  conversations per arm and run). A smaller `OBSERVER_LLM_PER_ARM` cuts the Gemini cost.
- Outputs go to `data/labels/observer/`: the labels files, 12 `features_<C>_<plan>.csv` and, written
  last, `inputs.txt`. The test split is never used.
- The script refuses to overwrite. After a crash, move the finished labels files in
  `data/labels/observer/` (and any `data/labels/llm_routed.jsonl`) away before rerunning.

## 5. Train

```bash
docker compose run --rm -T --no-deps harness python -m fpv.observer train   # reads data/labels/observer/inputs.txt
find data/models/observer/fs1 -name manifest.json | wc -l                   # 14: 7 tier sets x 2 classifiers
docker compose restart observer                                             # loads bundles at startup only
```

Each bundle is `data/models/observer/fs1/<classifier>/<tier_set>/model.joblib` plus `manifest.json`
(CV AUC, holdout AUC per group, control-mode shift). The bundles in the repo are the ones the
results below come from.

Settings (`src/fpv/telemetry_features.py`, scikit-learn 1.9.1, model seed 0 from `--seed`):
- `logistic`: median `SimpleImputer` (`keep_empty_features=True`), `StandardScaler`, then L1
  `LogisticRegression` (`solver="liblinear"`, `C=1.0`).
- `gradient_boosting`: `HistGradientBoostingClassifier` with default hyperparameters; missing
  values are encoded as -1.
- Evaluation: CV AUC is subject-grouped stratified 5-fold CV (`StratifiedGroupKFold`, shuffled
  with the model seed) on the whole pool. Holdout AUC fits on the train split and scores the
  validation split. No hyperparameters were tuned.
- Training data seeds: 42 (train, reused from the ablations), 43 and 44 (train), 42 (validation).

Write the AUC table and plot from the saved manifests (host venv; the harness mounts
`data/quality_reports/` read-only):
```bash
PYTHONPATH=src python -m fpv.observer report   # data/quality_reports/observer/{report.md,auc.png}
```

## 6. Use the observer

```bash
docker compose run --rm harness python -m fpv.agents.client verify \
    data/raw/Altered/Altered-Easy/1__M_Left_index_finger_CR.BMP 1 Left index --trial-id demo   # prints task_id
docker compose run --rm harness python -m fpv.agents.observer classify <task_id> --tiers t1 t2
```

The classifier defaults to `gradient_boosting`; add `--classifiers logistic gradient_boosting` to
compare both. The demo probe is arm C (an altered image of the claimed finger), so the expected
prediction is `genuine`.

Through the orchestrator (http://127.0.0.1:8000): "verify with observer, tiers T1+T2" uses
`gradient_boosting`; "verify with observer, tiers T1+T2, classifier logistic and gradient boosting"
asks for both.

The observer classifies every requested run from its telemetry alone and is never told the
pipeline's status. A NOT_ENROLLED or REJECTED_QUALITY run has no match hop, so its prediction
reflects that traffic pattern, not a comparison: in the training pool NOT_ENROLLED rows are 84
impostor to 6 genuine and REJECTED_QUALITY rows 135 to 126. The orchestrator says so when it reports
such a run.

The agents run whatever condition they were last started with. The training script ends in R0
(no padding, no latency floor), so the demo above measures R0.

## Known limits

- Trained on train-split and validation-split subjects only; the test split is never used.
- Conditions R0, R1 and R2 only.
- Multi-presentation training runs re-present the same probe image (`--continue-rejected`).
- The seed-42 train data comes from the earlier ablation run, so it was recorded under an older
  `pipeline_version` than the new runs.
- Control-mode shift between training runs and live runs (Requirement 6.7):
  - (a) A feature row holds only the controller server hop and the stage server hops. The
    orchestrator's client hop and the LLM latency are outside every feature.
  - (b) The pipeline, every `t2` and `t3` column and every response size are the same in both modes.
  - (c) `controller` training runs carry the metadata keys `trial_id` and `warmup` on the controller
    request and on every stage request. `llm_routed` training runs carry `trial_id` only and are
    15 bytes smaller per hop. Live orchestrator runs carry neither key, so their
    `t1__ctrl_req_bytes`, `t1__stage_req_bytes` and six `t1__<skill>_req_bytes_sum` columns sit
    30 bytes per hop (`,"trial_id":"<16 chars>"`) below the nearest training runs (the `llm_routed`
    ones). `python -m fpv.agents.client` runs without `--trial-id` (the demo in section 6) also omit
    `control_mode` on the controller request, so their `t1__ctrl_req_bytes` sits 58 bytes below;
    the controller adds `control_mode` to the stage requests, so the stage columns sit 30 below.
    Measured from `data/telemetry/controller.jsonl`: request metadata adds 103 bytes on `controller`
    hops, 88 on `llm_routed` hops, 58 on orchestrator hops and 30 on client hops. These gaps exist
    in R0 only: R1 and R2 pad every request to a multiple of 8192 bytes, which absorbs them.
  - (d) Second and third presentations of one task add 99 bytes (`taskId`, `contextId`) to
    `t1__ctrl_req_bytes` and set `t2__presentation_no` to 2 or 3. They are in the training pool.
    Measured over the 94 recorded multi-presentation tasks: every one of the 74 later presentations
    in R0 is exactly 99 bytes larger. In R1 and R2 the padding to a multiple of 8192 bytes absorbs
    the 99 bytes, so the delta there is 0.
  - (e) Lowering the columns of (c) by 30 bytes per hop on all 14,922 pool rows and rescoring with
    each saved `t1`-holding bundle (`control_mode_shift` in its `manifest.json`):

    | Model_ID | `flip_fraction` | `mean_abs_dp` |
    |---|---|---|
    | `logistic-t1-fs1` | 0.0088 | 0.0011 |
    | `logistic-t1+t2-fs1` | 0.0105 | 0.0015 |
    | `logistic-t1+t3-fs1` | 0.0004 | 0.0001 |
    | `logistic-t1+t2+t3-fs1` | 0.0022 | 0.0005 |
    | `gradient_boosting-t1-fs1` | 0.0023 | 0.0013 |
    | `gradient_boosting-t1+t2-fs1` | 0.0023 | 0.0013 |
    | `gradient_boosting-t1+t3-fs1` | 0.0008 | 0.0009 |
    | `gradient_boosting-t1+t2+t3-fs1` | 0.0008 | 0.0009 |

    At most about 1% of predictions flip, so the 30-byte gap barely moves the live predictions.
    The 58-byte controller-hop gap of client runs is not measured.
- `logistic` underfits. Its holdout AUC is 0.56 overall and about 0.71 in R0, against 0.88-0.89
  and 0.999 for `gradient_boosting`, although `t1__ctrl_resp_bytes` alone reaches AUC 0.95 in R0.
  The likely cause is the pooled conditions: byte counts sit near 750 in R0 and at exactly 8192 in
  R1 and R2, so one linear weight per feature cannot resolve the few-byte genuine/impostor
  difference inside R0. Per-condition models or a condition feature would address it; neither is
  implemented. This is why `gradient_boosting` is the default.
- Holdout groups with `presentation_group` `>1` hold 20 validation rows per condition (81 second
  and 81 third presentations in the whole pool), so their AUCs (for example 0.25 and 0.31) are
  noise. Read only the `1` groups and the overall AUC. Features that exist only for later
  presentations (`t3__*_2`, `t3__*_3`) are equally thin.
