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
caffeinate -dims nohup scripts/observer_training_data.sh > data/labels/observer_training.log 2>&1 &
tail -f data/labels/observer_training.log          # "== R0 ... start", "== R0 done", ..., "== all done"
```

- `caffeinate` (macOS) keeps the machine awake. Keep Docker Desktop running and the lid open or on power.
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
(CV AUC, holdout AUC per group, control-mode shift). `data/models/` is gitignored.

## 6. Use the observer

```bash
docker compose run --rm harness python -m fpv.agents.client verify \
    data/raw/Altered/Altered-Easy/1__M_Left_index_finger_CR.BMP 1 Left index --trial-id demo   # prints task_id
docker compose run --rm harness python -m fpv.agents.observer classify <task_id> --tiers t1 t2
```

Through the orchestrator (http://127.0.0.1:8000): "verify with observer, tiers T1+T2, classifier logistic".

## Known limits

- Trained on train-split and validation-split subjects only; the test split is never used.
- Conditions R0, R1 and R2 only.
- Multi-presentation training runs re-present the same probe image (`--continue-rejected`).
- The seed-42 train data comes from the earlier ablation run, so it was recorded under an older
  `pipeline_version` than the new runs.
- Control-mode shift (Requirement 6.7): to be filled in from each `t1`-holding bundle's
  `manifest.json` (`flip_fraction`, `mean_abs_dp`) after the run.
