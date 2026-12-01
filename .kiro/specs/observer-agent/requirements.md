# Requirements Document

Observer Agent: live genuine vs impostor inference from A2A telemetry.

## Introduction

Phase 2 (spec `a2a-agents-telemetry`) captures every A2A hop and reduces telemetry into one feature row per controller run (`src/fpv/telemetry_features.py`, `FEATURE_SET_VERSION = "fs1"`). The modeling and ablation experiments (`negative-control`, `ablation`, `data/quality_reports/side_channel/ablation_report.md`) fit L1 logistic regression (`cv_auc`) and HistGradientBoosting (`gb_auc`) on the threat-tier column groups `t1__` (sizes and timing), `t2__` (structure and lifecycle) and `t3__` (payload content), and report subject-grouped CV AUC. Those models exist only inside cross-validation folds; no fitted classifier is saved today.

This feature adds:

- a **Training_Data_Script** that produces labeled runs and feature CSVs for new scenarios (additional seeds on train subjects, validation-split subjects, `llm_routed` control mode, multi-presentation attempts) under the three ablation Conditions R0, R1 and R2, with the `test` split held out;
- a **Model_Trainer** that pools the existing ablation CSVs and the new scenario CSVs into one Training_Pool and fits and saves one classifier per Classifier and Tier_Set on it, using all rows of the four experiment arms (A, B, C, C') and the same model pipelines and feature columns as the experiments, and reports subject-grouped CV AUC and a validation-subject Holdout_AUC;
- an **Observer_Agent**, a deterministic A2A server with one skill, `classify_attempt`, that reads the telemetry of one live verification run, computes its feature row with the same reducer code used for training, and returns one genuine vs impostor prediction per requested Classifier from the models of the requested Tier_Set;
- **Observer_Parameters** on the Orchestrator's `verify` tool, so the operator asks for observer inference per verification attempt in the ADK prompt (for example "verify with observer, tiers T1+T2, classifier gradient boosting"). The Orchestrator then calls `classify_attempt` after the controller call returns and reports the Observer_Agent's predictions separately from the pipeline's verification result;
- an **Observer_CLI**, a command-line client of `classify_attempt` for one existing Controller_Agent task ID, following the `python -m fpv.agents.client` conventions. A new attempt is triggered with the existing `python -m fpv.agents.client verify` command, which prints the task ID; the Observer_CLI itself never triggers or reads a verification.

The Observer_Agent plays the passive observer of the leakage study. Its input is the controller task ID, the Tier_Set and the Classifiers only. It never receives the verification decision, the match score or any ground-truth label, and the `oracle__` columns are excluded from every model.

Out of scope: new feature columns, model families other than the two Classifiers, an LLM in the observer, retraining at request time, a separate demo web page, observer inference for `enroll`, training on the `test` split, Conditions other than R0, R1 and R2, the earlier `features_run300*.csv` re-runs (the same trial plan and Conditions as `features_ablation_R*.csv`, so they would double count), and normalizing request metadata between control modes (see Requirement 6.7 for the remaining shift).

## Glossary

- **A2A**: Agent2Agent protocol, JSON-RPC binding (`a2a-sdk` 1.3.0), as used by the existing agents in `src/fpv/agents/`.
- **Controller_Agent**: the existing deterministic controller A2A server (`python -m fpv.agents.serve controller`) with skills `enroll` and `verify`.
- **Orchestrator**: the existing ADK `LlmAgent` in `src/fpv_orchestrator/agent.py`, with tools `confirm_claim`, `enroll` and `verify`, its callbacks `before_model`, `before_tool`, `after_tool` and `after_model`, and its `INSTRUCTION` prompt.
- **Feature_Reducer**: the existing module `fpv.telemetry_features`, in particular `run_features`, `tier_columns`, `_num`, `cv_auc`, `gb_auc` and `FEATURE_SET_VERSION`.
- **Run**: one Controller_Agent `SendMessage` hop and its stage hops, the unit of one feature row.
- **Tier**: one of the selectable column groups `t1`, `t2` and `t3`, as defined by the column prefixes of the Feature_Reducer. The `oracle` group is not a Tier for this feature.
- **Tier_Set**: a non-empty subset of {`t1`, `t2`, `t3`}; seven Tier_Sets exist. Its canonical name joins the Tiers in that order with `+` (for example `t1+t3`).
- **Classifier**: one of `logistic` (the L1 logistic regression pipeline of the Feature_Reducer `cv_auc` function) and `gradient_boosting` (the HistGradientBoosting model of the Feature_Reducer `gb_auc` function).
- **Feature_Columns**: for a Tier_Set, the ordered union of `tier_columns(header, tier)` over its Tiers, taken from the Training_Pool header.
- **Excluded_Columns**: every column outside the Feature_Columns, including the `oracle__` columns, the `cov__` covariates, the identifiers (`run_id`, `trial_id`, `task_id`, `t_wall`, `control_mode`, `operation`, `feature_set_version`) and the label columns (`arm`, `genuine`, `alteration`, `difficulty`, `subject`, `split`, `seed`, `label_warmup`).
- **Condition**: one of the side-channel ablation settings of `scripts/side_channel_ablations.sh`: `R0` (no mitigation), `R1` (`FPV_PAD_BYTES=8192`) and `R2` (`FPV_PAD_BYTES=8192`, `FPV_MATCHER_MIN_LATENCY_MS=1000`).
- **Harness**: the existing `fpv evaluate --backend a2a|llm_routed` command (`src/fpv/cli.py`, `src/fpv/arms.py`), with options `--split`, `--seed`, `--per-arm` and `--labels`.
- **Training_Data_Script**: the new script `scripts/observer_training_data.sh` that runs the Harness for the new scenarios and exports their feature CSVs.
- **Extra_Seeds**: the Harness seeds the Training_Data_Script uses on train-split subjects besides the existing seed 42, defaulting to 43 and 44.
- **Training_Input**: one pair of a Condition and a features CSV written by `python -m fpv.telemetry_features export`.
- **Training_Pool**: the union of the selected rows of all Training_Inputs, each row tagged with the Condition of its Training_Input.
- **Holdout_AUC**: the ROC AUC of a model fitted on the train-split rows of the Training_Pool and scored on its validation-split rows, whose subjects are disjoint from the train-split subjects (420 train, 90 validation and 90 test subjects in `data/processed/dataset_splits.csv`).
- **Model_Trainer**: the new command that fits and saves one Model_Bundle per Classifier and Tier_Set.
- **Model_Bundle**: the saved model for one Classifier and one Tier_Set plus its Manifest.
- **Manifest**: a JSON file in a Model_Bundle recording the Classifier, the Tier_Set, the ordered Feature_Columns, `feature_set_version`, `pipeline_version`, the scikit-learn version, the path, Condition and sha256 of every Training_Input, the sha256 of the model file, the model seed, the Training_Pool composition (row counts per arm, per class, per Condition, per `control_mode`, per `t2__presentation_no`, per `split` and per `seed`, and the number of distinct subjects), the subject-grouped CV AUC and the Holdout_AUC values.
- **Model_ID**: the identifier of a Model_Bundle, built from the Classifier, the Tier_Set name and the `feature_set_version` (for example `logistic-t1+t2-fs1`).
- **Observer_Agent**: the new A2A server that exposes the `classify_attempt` skill.
- **Classify_Request**: the data part of a `classify_attempt` message, holding `task_id` (a Controller_Agent task ID), `tiers` (a list of Tier names) and `classifiers` (a list of Classifier names).
- **Prediction**: one entry of a Classification for one Classifier: `classifier`, `model_id`, `prediction` (`genuine` or `impostor`), `p_genuine` and `cv_auc`.
- **Classification**: the `classify_attempt` result: `task_id`, `run_t_wall`, `tiers`, `feature_set_version` and `predictions`, a list with one Prediction per requested Classifier.
- **Observer_Parameters**: the optional `verify` tool parameters `observer` (boolean), `observer_tiers` (list of Tier names) and `observer_classifiers` (list of Classifier names).
- **Observer_Report**: the `observer` key of the Orchestrator `verify` tool response, holding either the Classification or an observer error code and message.
- **Observer_CLI**: the new command `python -m fpv.agents.observer classify`, an A2A client that sends one Classify_Request to the Observer_Agent and prints the Classification.
- **Telemetry_Store**: the existing append-only JSONL files and blob store under `data/telemetry/`.
- **Genuine_Label**: the `genuine` label column of the features CSV (true for arms A and C, false for arms B and C').

## Requirements

### Requirement 1: Tier sets and feature columns

**User Story:** As a researcher, I want the selectable tiers to map to exactly the columns the experiments used, so that a live prediction answers the same question as the ablation report.

#### Acceptance Criteria

1. THE Model_Trainer SHALL derive the Feature_Columns of each Tier_Set with the Feature_Reducer `tier_columns` function applied to the Training_Pool header.
2. THE Model_Trainer SHALL support exactly the seven Tier_Sets that are non-empty subsets of {`t1`, `t2`, `t3`}.
3. FOR ALL Tier_Sets, THE Model_Trainer SHALL produce Feature_Columns that contain no Excluded_Columns.
4. FOR ALL Tier_Sets, THE Model_Trainer SHALL produce Feature_Columns equal to the union of the Feature_Columns of the single-Tier sets of that Tier_Set, with no duplicate column.

### Requirement 2: Model training and saved artifacts

**User Story:** As a researcher, I want one trained model saved per classifier and tier combination, trained on a pool of conditions, seeds, subjects, control modes and presentations, so that the Observer_Agent serves models that generalize past one trial plan instead of refitting at request time.

#### Acceptance Criteria

1. THE Model_Trainer SHALL pool into the Training_Pool every row of every Training_Input with `control_mode` in {`controller`, `llm_routed`}, arm in {A, B, C, C'} and `split` in {`train`, `validation`}, with the Genuine_Label as the target.
2. WHEN the Model_Trainer runs on the Training_Pool, THE Model_Trainer SHALL fit, for each Tier_Set, the `logistic` Classifier with the same pipeline as the Feature_Reducer `cv_auc` function (median imputation, standard scaling, L1 logistic regression with `liblinear`, `C=1.0`).
3. WHEN the Model_Trainer runs on the Training_Pool, THE Model_Trainer SHALL fit, for each Tier_Set, the `gradient_boosting` Classifier with the same model as the Feature_Reducer `gb_auc` function (`HistGradientBoostingClassifier` with default settings and `random_state` equal to the seed).
4. THE Model_Trainer SHALL convert every CSV cell with the Feature_Reducer `_num` function, SHALL set all-missing columns to 0.0 for the `logistic` Classifier as `cv_auc` does, and SHALL replace missing values with -1.0 for the `gradient_boosting` Classifier as `gb_auc` does.
5. WHEN the Model_Trainer fits a Classifier on a Tier_Set, THE Model_Trainer SHALL record in the Manifest the 5-fold CV AUC computed on the Training_Pool rows, target and Feature_Columns by the Feature_Reducer `cv_auc` function for `logistic` and `gb_auc` function for `gradient_boosting`, which group folds by `subject` so that every row of one subject, across all Conditions, seeds, control modes and presentations, falls in one fold.
6. WHEN the Model_Trainer fits a Classifier on a Tier_Set, THE Model_Trainer SHALL record in the Manifest the Holdout_AUC over all validation-split rows and the Holdout_AUC of each group of validation-split rows sharing one Condition, one `control_mode` and one presentation group (`t2__presentation_no` equal to 1, or above 1), with the row count of each group.
7. THE Model_Trainer SHALL fit the saved model of each Model_Bundle on all Training_Pool rows, including the validation-split rows.
8. THE Model_Trainer SHALL write one Model_Bundle per Classifier and Tier_Set under `data/models/observer/<feature_set_version>/<classifier>/<tier_set_name>/`, containing the model file and the Manifest.
9. THE Model_Trainer SHALL accept Training_Inputs as repeated `--input CONDITION CSV` arguments, and SHALL default to the Training_Inputs written by the Training_Data_Script (Requirement 9.6).
10. WHEN the Model_Trainer runs twice on the same Training_Inputs with the same seed, THE Model_Trainer SHALL produce Model_Bundles whose predicted probabilities are identical on every Training_Pool row.
11. IF a Training_Input has a `feature_set_version` other than the Feature_Reducer `FEATURE_SET_VERSION`, THEN THE Model_Trainer SHALL exit with a non-zero status and an error message naming the Training_Input and both versions.
12. IF a Training_Input lacks the Genuine_Label, `subject`, `split` or `seed` column, or its header differs from the header of the first Training_Input, THEN THE Model_Trainer SHALL exit with a non-zero status and an error message naming the Training_Input and the missing or differing column.
13. IF the Training_Pool holds fewer than two classes, or holds no row of one of the arms A, B, C and C', THEN THE Model_Trainer SHALL exit with a non-zero status and an error message naming the missing class or arm.
14. IF any Training_Input holds a row with `split` equal to `test`, THEN THE Model_Trainer SHALL exit with a non-zero status and an error message naming the Training_Input, before fitting any model.
15. IF two Training_Inputs both hold `controller` rows with the same Condition, `split` and `seed`, THEN THE Model_Trainer SHALL exit with a non-zero status and an error message naming both Training_Inputs, so that one trial plan under one Condition is counted once.
16. IF one subject appears in both train-split and validation-split rows of the Training_Pool, THEN THE Model_Trainer SHALL exit with a non-zero status and an error message naming the subject.
17. THE Model_Trainer SHALL keep `data/models/` out of git.

### Requirement 3: Train/serve feature parity

**User Story:** As a researcher, I want live features computed by the training code itself, so that a live prediction has no train/serve skew.

#### Acceptance Criteria

1. WHEN the Observer_Agent classifies a Run, THE Observer_Agent SHALL compute the feature row with the Feature_Reducer `run_features` function over the Run's Controller_Agent hop and the stage hops selected by the same rule as the Feature_Reducer `reduce` function (same `parent_task_id`, start inside the controller hop, warm-up hops dropped).
2. THE Observer_Agent SHALL build the model input vector of each Classifier from the Manifest's ordered Feature_Columns, converting each value with the Feature_Reducer `_num` function and, for the `gradient_boosting` Classifier, replacing missing values with -1.0.
3. FOR ALL non-warm-up Runs in a recorded Telemetry_Store and FOR ALL Classifiers, THE Observer_Agent SHALL build an input vector equal, element by element with NaN equal to NaN, to the vector the Model_Trainer builds from the same Run's row in the CSV written by the Feature_Reducer `export` command.
4. IF a Manifest's `feature_set_version` differs from the Feature_Reducer `FEATURE_SET_VERSION`, THEN THE Observer_Agent SHALL refuse to load that Model_Bundle and SHALL log the mismatch.
5. IF a Manifest's scikit-learn version differs from the installed scikit-learn version, THEN THE Observer_Agent SHALL refuse to load that Model_Bundle and SHALL log the mismatch.
6. IF the sha256 of a model file differs from the sha256 recorded in its Manifest, THEN THE Observer_Agent SHALL refuse to load that Model_Bundle and SHALL log the mismatch.

### Requirement 4: Independence from the verification decision

**User Story:** As a researcher, I want the observer to predict only from communication telemetry, so that its prediction is evidence of leakage and not a copy of the pipeline's decision.

#### Acceptance Criteria

1. THE Observer_Agent SHALL accept a Classify_Request whose data part holds only the keys `task_id`, `tiers` and `classifiers`.
2. IF a Classify_Request data part holds any key other than `task_id`, `tiers` and `classifiers`, THEN THE Observer_Agent SHALL end the task `rejected` with error code `invalid_input` without classifying.
3. THE Observer_Agent SHALL pass to each Classifier only the values of the Feature_Columns of the requested Tier_Set.
4. FOR ALL recorded Runs and FOR ALL Classifiers, WHEN only the `status`, `score` or `match` fields of the Controller_Agent response body are changed, THE Observer_Agent SHALL return the same `p_genuine` for the Run.
5. THE Observer_Agent SHALL read only the Telemetry_Store and the Model_Bundles, and SHALL have no access to `data/labels`, `data/a2a` or `data/orchestrator`.
6. THE Observer_Agent SHALL send no A2A message to the Controller_Agent, to the Orchestrator or to any stage agent.

### Requirement 5: The `classify_attempt` A2A skill

**User Story:** As an operator, I want the classification exposed as a skill on the Observer_Agent, so that the Orchestrator or any A2A client can ask for a live prediction.

#### Acceptance Criteria

1. THE Observer_Agent SHALL publish an AgentCard at `/.well-known/agent-card.json` listing the skill `classify_attempt`, using the existing `fpv.agents.serve` server, executor and telemetry middleware.
2. WHEN the Observer_Agent receives a valid Classify_Request, THE Observer_Agent SHALL classify the most recent non-warm-up Run of the given Controller_Agent task with the Model_Bundle of each requested Classifier for the requested Tier_Set.
3. WHEN a classification succeeds, THE Observer_Agent SHALL end the task `completed` with the Classification as an artifact, holding one Prediction per requested Classifier in the requested order.
4. THE Observer_Agent SHALL set the `prediction` of each Prediction to `genuine` if `p_genuine` is at least 0.5 and to `impostor` otherwise.
5. IF `tiers` is empty, holds a value outside {`t1`, `t2`, `t3`} or holds a duplicate, THEN THE Observer_Agent SHALL end the task `rejected` with error code `invalid_input`.
6. IF `classifiers` is empty, holds a value outside {`logistic`, `gradient_boosting`} or holds a duplicate, THEN THE Observer_Agent SHALL end the task `rejected` with error code `invalid_input`.
7. IF no Model_Bundle is loaded for one of the requested Classifiers with the requested Tier_Set, THEN THE Observer_Agent SHALL end the task `failed` with error code `model_unavailable` and a message naming the missing Model_ID.
8. IF the Telemetry_Store holds no Controller_Agent `verify` hop for the given task 10 seconds after the request arrived, THEN THE Observer_Agent SHALL end the task `failed` with error code `telemetry_not_found`.
9. WHEN the Controller_Agent hop of the Run is present in the Telemetry_Store, THE Observer_Agent SHALL return the Classification within 5 seconds on the Telemetry_Store size of the phase 2 experiments (about 500 MB).
10. THE Observer_Agent SHALL load every Model_Bundle at startup and SHALL report healthy on `/healthz` only after loading finished.
11. FOR ALL Telemetry_Stores, THE Feature_Reducer SHALL produce the same feature rows with and without the Observer_Agent's own hop records present.
12. THE Observer_Agent SHALL import and call no LLM.

### Requirement 6: Deployment

**User Story:** As an operator, I want the Observer_Agent started with the other agents, so that observer inference is available with one command.

#### Acceptance Criteria

1. THE Observer_Agent SHALL run as a `docker compose` service from the phase 1 toolchain image, with `restart: unless-stopped` and a healthcheck on `/healthz`, on the internal `a2a` network only.
2. THE Observer_Agent service SHALL mount `data/models` read-only and `data/telemetry` read-write, the write access serving only the Observer_Agent's own telemetry of Requirement 6.3.
3. THE Observer_Agent SHALL write its own telemetry to `data/telemetry/observer.jsonl` through the existing telemetry writer.
4. WHERE no Model_Bundle exists, THE Observer_Agent SHALL start, log that no models are loaded, and answer every Classify_Request with `model_unavailable`.
5. THE Orchestrator SHALL read the Observer_Agent URL from `FPV_OBSERVER_URL`, defaulting to `http://observer:8080/`.
6. THE README SHALL document the Training_Data_Script command, the training command, the start command, an example ADK prompt that requests observer inference, an example Observer_CLI command, and the known limits: the models cover the train-split and validation-split subjects only, with the test-split subjects never used for training; the models cover only the Conditions R0, R1 and R2; the multi-presentation training Runs re-present the same probe image, while a live operator may present a new image; and the control-mode shift of Requirement 6.7.
7. THE README SHALL state the control-mode shift between training Runs and live Runs: (a) the feature vector holds only the Controller_Agent server hop and the stage server hops, so the Orchestrator's client hop and the LLM latency are outside every feature; (b) the pipeline, the Tier `t2` and `t3` columns and every response size are identical between modes; (c) the Training_Pool holds `controller` Runs, which carry the message metadata keys `trial_id` and `warmup` on the Controller_Agent request and on every stage request, and `llm_routed` Runs, which carry `trial_id` only and are 15 bytes smaller per hop, while live Orchestrator Runs and `python -m fpv.agents.client` Runs without `--trial-id` carry neither key, so `t1__ctrl_req_bytes`, `t1__stage_req_bytes` and the six `t1__<skill>_req_bytes_sum` columns of a live Run remain 30 bytes per hop below the nearest training Runs (the `llm_routed` Runs); (d) second and third presentations of one task, which add 99 bytes (`taskId` and `contextId`) to `t1__ctrl_req_bytes` and set `t2__presentation_no` to 2 or 3, are part of the Training_Pool; (e) the fraction of flipped predictions and the mean absolute change in `p_genuine` when the columns of (c) are lowered by 30 bytes per hop on the Training_Pool rows, measured with the saved Model_Bundles for each Classifier and each Tier_Set holding `t1`.

### Requirement 7: Observer inference requested per verification attempt

**User Story:** As an operator, I want to say in my ADK prompt whether the observer should classify a verification attempt, with which tiers and classifiers, so that I can watch the side channel at work without changing the verification itself.

#### Acceptance Criteria

1. THE Orchestrator `verify` tool SHALL accept the Observer_Parameters, with `observer` defaulting to false and `observer_classifiers` defaulting to [`gradient_boosting`].
2. THE Orchestrator `INSTRUCTION` SHALL tell the model to set `observer` to true only when the operator's message asks for observer inference, and to take `observer_tiers` and `observer_classifiers` from that message (for example "verify with observer, tiers T1+T2, classifier logistic and gradient boosting").
3. FOR ALL `verify` calls, THE Orchestrator SHALL send the Controller_Agent the same message parts and metadata whatever the Observer_Parameters are.
4. WHILE `observer` is false, THE Orchestrator SHALL call no Observer_Agent and SHALL return the `verify` tool response with the same keys as before this feature.
5. IF `observer` is true and `observer_tiers` is empty, holds a value outside {`t1`, `t2`, `t3`} or holds a duplicate, THEN THE Orchestrator `before_tool` callback SHALL block the `verify` call with `guardrail_block` and a reason asking for valid Tiers, before any message is sent to the Controller_Agent.
6. IF `observer` is true and `observer_classifiers` is empty, holds a value outside {`logistic`, `gradient_boosting`} or holds a duplicate, THEN THE Orchestrator `before_tool` callback SHALL block the `verify` call with `guardrail_block` and a reason asking for valid Classifiers, before any message is sent to the Controller_Agent.
7. WHEN `observer` is true and the Controller_Agent `verify` call returned, THE Orchestrator SHALL send one Classify_Request holding only the Controller_Agent task ID, `observer_tiers` and `observer_classifiers` to the Observer_Agent through the existing `A2AClient`.
8. WHEN the Classification arrives, THE Orchestrator SHALL put the Classification in the Observer_Report of the `verify` tool response, separate from the pipeline's `status`, `message`, `score` and `threshold`.
9. IF the Observer_Agent returns an error or does not answer within 30 seconds, THEN THE Orchestrator SHALL put the error code (`observer_unavailable` when no answer arrives) and message in the Observer_Report and SHALL return the pipeline's `status` and `message` unchanged.
10. THE Orchestrator `INSTRUCTION` SHALL tell the model to report the pipeline result first and the Observer_Report in a separate sentence labeled as the observer's prediction, naming for each Prediction the Classifier, the prediction, `p_genuine` to three decimals and the CV AUC.
11. WHEN the `after_model` callback substitutes the final reply with the pipeline's message, THE Orchestrator SHALL append the Observer_Report of the same `verify` call to the substituted reply.

### Requirement 8: Observer inference from the command line

**User Story:** As an operator, I want to ask for the observer's prediction on a verification attempt from the command line, so that I can classify attempts made outside the ADK chat.

#### Acceptance Criteria

1. THE Observer_CLI SHALL take one positional Controller_Agent task ID, a `--tiers` option holding one or more Tier names and a `--classifiers` option holding one or more Classifier names defaulting to `gradient_boosting`, parsed with `argparse` under `prog="python -m fpv.agents.observer"` as `python -m fpv.agents.client` does.
2. THE Observer_CLI SHALL accept Tier names case-insensitively (`T1` and `t1` alike) and SHALL send them in lowercase.
3. IF `--tiers` is empty, holds a value outside {`t1`, `t2`, `t3`} (including `oracle`) or holds a duplicate, THEN THE Observer_CLI SHALL print the error code `invalid_input` with a message naming the invalid value, SHALL exit with a non-zero status, and SHALL send no message.
4. IF `--classifiers` is empty, holds a value outside {`logistic`, `gradient_boosting`} or holds a duplicate, THEN THE Observer_CLI SHALL print the error code `invalid_input` with a message naming the invalid value, SHALL exit with a non-zero status, and SHALL send no message.
5. WHEN the arguments are valid, THE Observer_CLI SHALL send one Classify_Request holding only `task_id`, `tiers` and `classifiers` to the Observer_Agent through the existing `A2AClient`, at the URL read from `FPV_OBSERVER_URL` with the default `http://observer:8080/`.
6. WHEN the Observer_Agent ends the task `completed`, THE Observer_CLI SHALL print, for each Prediction in the requested order, the `classifier`, the `prediction`, `p_genuine` to three decimals, the `model_id` and the `cv_auc`, and SHALL exit with status 0.
7. IF the Observer_Agent ends the task `rejected` or `failed`, THEN THE Observer_CLI SHALL print the Observer_Agent's error code (`invalid_input`, `model_unavailable` or `telemetry_not_found`) and message, and SHALL exit with a non-zero status.
8. IF the Observer_Agent does not answer within 30 seconds, THEN THE Observer_CLI SHALL print the error code `observer_unavailable` and SHALL exit with a non-zero status.
9. THE Observer_CLI SHALL accept no argument carrying a verification decision, score, threshold or label, and SHALL read no file under `data/labels`, `data/a2a` or `data/orchestrator`.
10. THE Observer_CLI SHALL send no message to the Controller_Agent.
11. THE README SHALL document triggering a new attempt with the existing `python -m fpv.agents.client verify` command, whose printed `task_id` the operator passes to the Observer_CLI.

### Requirement 9: Training data for additional scenarios

**User Story:** As a researcher, I want labeled runs from more seeds, more subjects, the `llm_routed` control mode and multi-presentation attempts under every Condition, so that the observer's models are not fitted to one trial plan of 1180 trials.

#### Acceptance Criteria

1. THE Training_Data_Script SHALL follow the conventions of `scripts/side_channel_ablations.sh`: run from the repository root, refuse to run with uncommitted changes under `src`, `configs`, `docker` or `docker-compose.yml` or with an image `GIT_COMMIT` other than `HEAD`, refuse to overwrite an existing labels file, and restart the agents for each Condition with that Condition's `FPV_PAD_BYTES` and `FPV_MATCHER_MIN_LATENCY_MS`.
2. FOR EACH Condition and EACH Extra_Seed, THE Training_Data_Script SHALL run the Harness with `--backend a2a --split train --seed <seed> --per-arm 300 --continue-rejected`.
3. FOR EACH Condition, THE Training_Data_Script SHALL run the Harness with `--backend a2a --split validation --seed 42 --per-arm 300 --continue-rejected`.
4. FOR EACH Condition, THE Training_Data_Script SHALL run the Harness with `--backend llm_routed` and a `--per-arm` value defaulting to 25, once over the existing `data/labels/ablation_<Condition>.jsonl` labels and once over the validation labels of Requirement 9.3, with the agents running under that Condition.
5. THE Training_Data_Script SHALL use only the `train` and `validation` splits.
6. THE Training_Data_Script SHALL export, with `python -m fpv.telemetry_features export`, one features CSV per labels file of Requirements 9.2 and 9.3 and per existing `data/labels/ablation_<Condition>.jsonl`, under `data/labels/observer/`, each CSV holding the `controller` Runs and the `llm_routed` Runs of its labels file, and SHALL record the Condition of each CSV for the Model_Trainer.
7. THE Training_Data_Script SHALL leave the existing labels JSONL files and features CSVs under `data/labels/` unchanged.
8. THE Feature_Reducer `export` command SHALL write the `seed` field of each label record as a `seed` label column.
9. WHERE the Harness `--continue-rejected` option is given, WHEN the Controller_Agent ends a trial's task in the `input-required` state, THE Harness SHALL send the same probe again as a new message on the same task (`taskId` and `contextId`) with the same `trial_id` and `warmup` metadata, until the Controller_Agent ends the task in a state other than `input-required`.
10. WHILE the Harness `--continue-rejected` option is absent, THE Harness SHALL send the same messages as before this feature.
