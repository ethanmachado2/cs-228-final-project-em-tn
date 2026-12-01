# cs-228-final-project-em-tn
CS228 Final Project for Ethan Machado and Tyler Nguyen.

## Architecture

![Architecture: clients, controller and stage agents, template storage, passive observer and mitigations](docs/figures/architecture.png)

Sources in [docs/figures/](docs/figures/): [architecture.pdf](docs/figures/architecture.pdf) and [architecture.drawio](docs/figures/architecture.drawio). [gen_architecture.py](docs/figures/gen_architecture.py) writes the `.drawio` file; export the PNG and PDF from draw.io.

## Data preprocessing

Download, quality checks, label validation, duplicate handling and the train/validation/test split of SOCOFing: scripts in [data_preprocessing/](data_preprocessing/), run order in [src/fpv/README.md](src/fpv/README.md#1-get-and-split-the-dataset-host).

Spec: none. Data preprocessing was built without a Kiro spec.

## Fingerprint pipeline (fpv)

Setup, the enroll/verify flow and how to reproduce the baseline: [src/fpv/README.md](src/fpv/README.md).

Spec: [.kiro/specs/fingerprint-pipeline-baseline/](.kiro/specs/fingerprint-pipeline-baseline/) ([requirements](.kiro/specs/fingerprint-pipeline-baseline/requirements.md), [design](.kiro/specs/fingerprint-pipeline-baseline/design.md), [tasks](.kiro/specs/fingerprint-pipeline-baseline/tasks.md)).

## Phase 2: A2A agents, telemetry and side-channel ablations

Always-on A2A stage agents, telemetry capture, labeled trial arms, the feature reducer and the padding / constant-time ablations: [src/fpv/README.md, section 8](src/fpv/README.md#8-phase-2-always-on-a2a-agents-and-telemetry).

Spec: [.kiro/specs/a2a-agents-telemetry/](.kiro/specs/a2a-agents-telemetry/) ([requirements](.kiro/specs/a2a-agents-telemetry/requirements.md), [design](.kiro/specs/a2a-agents-telemetry/design.md), [tasks](.kiro/specs/a2a-agents-telemetry/tasks.md)). `.kiro/specs/multi-agent-trust-telemetry/` is the earlier, superseded design.

## Phase 3: Observer agent

A side-channel classifier agent that predicts genuine vs impostor from a run's telemetry. Prerequisites (venv, Docker images, Gemini credentials), training data generation, training and use: [docs/observer_training.md](docs/observer_training.md). Demo across R0, R1 and R2, from the CLI and the ADK UI: [docs/demo.md](docs/demo.md).

Spec: [.kiro/specs/observer-agent/](.kiro/specs/observer-agent/) ([requirements](.kiro/specs/observer-agent/requirements.md), [design](.kiro/specs/observer-agent/design.md), [tasks](.kiro/specs/observer-agent/tasks.md)).

## Results

Every result is a generated report under [data/quality_reports/](data/quality_reports/), written by committed code and stamped with the `pipeline_version` (commit) that produced it:

| Result | Report | Written by |
|---|---|---|
| Test-split baseline (FMR, FNMR, FTA, FTE) | [baseline_v1.md](data/quality_reports/baseline_v1.md), `test_report_<config_set_id>.json` | `fpv evaluate --split test` |
| Threshold calibration | `calibration/<config_set_id>/calibration.md` | `fpv calibrate` |
| Attempt-policy characterization | [characterization/summary.md](data/quality_reports/characterization/summary.md) | `scripts/characterize.py` |
| Side-channel ablations | [side_channel/ablation_report.md](data/quality_reports/side_channel/ablation_report.md) | `scripts/side_channel_ablations.sh` |
| Observer model AUCs (table and plot) | [observer/report.md](data/quality_reports/observer/report.md) | `python -m fpv.observer report` (models: `python -m fpv.observer train`) |
| EDA figures and summaries | [EDA/results/](EDA/results/), [EDA/figures/](EDA/figures/) | `EDA/univariate.py`, `EDA/bivariate.py`, `EDA/classbalance.py` |

Observer model checkpoints and manifests: [data/models/observer/fs1/](data/models/observer/fs1/). Run logs: `data/labels/*.log` and `data/labels/ablation_auc.txt`.

How to keep results traceable: [src/fpv/README.md, section 2](src/fpv/README.md#2-build-the-toolchain-image).
