# Implementation Plan: Observer Agent

## Overview

Implement the design in Python, in increasing order of dependency: error codes and the test
dependency; the shared `row_vector`/`design_matrix` builders and the `seed` export column in
`fpv.telemetry_features`; the Harness `--continue-rejected` flag; the shared observer helpers and the
pooled Model_Trainer in `src/fpv/observer.py`; serve-time feature building and model loading; the
Observer_Agent as a new `observer` entry in `fpv.agents.serve`; the Observer_CLI in
`src/fpv/agents/observer.py`; the Orchestrator Observer_Parameters in `src/fpv_orchestrator/agent.py`;
the Training_Data_Script; compose and `.gitignore` wiring; then the manual training run and the README,
which quotes measured Manifest values.

scikit-learn is not installed in the host `.venv`. Every test that fits or loads a model uses
`pytest.importorskip("sklearn")` and runs in the `fpv-toolchain:phase1` container
(`scikit-learn==1.9.1`). Pure tests (Properties 2, 4, 5, 8, 9, 10, 11, 12 and argument validation) run
on the host. Property tests use Hypothesis with `@settings(max_examples=100)` and carry the tag
`# Feature: observer-agent, Property N: <text>`.

## Tasks

- [x] 1. Add test dependency and error codes
  - Add `hypothesis` to `requirements-dev.txt`
  - Add `model_unavailable`, `telemetry_not_found` and `observer_unavailable` to `codec.ErrorCode` in `src/fpv/agents/codec.py` (`invalid_input` already exists)
  - _Requirements: 5.7, 5.8, 7.9, 8.7, 8.8_

- [x] 2. Shared builders and `seed` column in the Feature_Reducer
  - [x] 2.1 Factor shared builders out of `cv_auc`/`gb_auc` and add `seed` to the export in `src/fpv/telemetry_features.py`
    - `logistic_estimator(seed)`: today's `make_pipeline(SimpleImputer(median, keep_empty_features=True), StandardScaler(), LogisticRegression(l1_ratio=1.0, solver="liblinear", C=1.0, random_state=seed))`
    - `gb_estimator(seed)`: `HistGradientBoostingClassifier(random_state=seed)`
    - `row_vector(row, cols, classifier)`: `[_num(row[c]) ...]`, NaN to -1.0 for `gradient_boosting`; used at train and at serve
    - `design_matrix(rows, cols, classifier)`: stacks `row_vector`; for `logistic` zeroes columns that are all-NaN over `rows` (fit-time rule)
    - `cv_auc` and `gb_auc` call the helpers and keep their signatures and results
    - `LABEL_COLUMNS` gains `"seed"` (no tier prefix, so Feature_Columns are unchanged); update tests that pin the header length
    - _Requirements: 2.2, 2.3, 2.4, 3.2, 9.8_

  - [ ]* 2.2 Write unit tests for the shared builders and the `seed` column in `tests/test_telemetry_features.py`
    - `row_vector`/`design_matrix` NaN handling for both Classifiers, on the host
    - Export header holds `seed` with the label record's value
    - Under `importorskip("sklearn")`: `cv_auc` and `gb_auc` return the same AUC as before the refactor on a small fixed dataset
    - _Requirements: 2.2, 2.3, 2.4, 9.8_

- [x] 3. Harness `--continue-rejected`
  - [x] 3.1 Add the flag in `src/fpv/cli.py` and the re-send loop in `run_a2a` in `src/fpv/arms.py`
    - `fpv evaluate` gains `--continue-rejected` (`store_true`, default off); `cmd_evaluate_a2a` passes `continue_rejected=args.continue_rejected`; `llm_routed` ignores it
    - In `run_a2a.send`: while the flag is set and the state is `input-required` and `n < conf.max_presentations`, call `client.call(p, meta, task_id=task.id, context_id=task.context_id)` with the same payload and metadata
    - Add the comment `# shortcut: bounded by max_presentations in case the controller's in-memory counter was reset mid-task; the controller itself ends the task rejected at that limit.`
    - One label record per trial, written before the first send, as today; `counts` records the final state
    - _Requirements: 9.9, 9.10_

  - [ ]* 3.2 Write property test for the re-send loop in `tests/test_arms.py`
    - **Property 12: `--continue-rejected` re-presents the same probe**
    - Fake client returns a generated sequence of k `input-required` states (k < `max_presentations`) then one other state and records each `call(payload, metadata, task_id, context_id)`
    - **Validates: Requirements 9.9, 9.10**

- [x] 4. Tier sets, feature columns and request validation in `src/fpv/observer.py`
  - [x] 4.1 Add constants and pure helpers
    - `TIERS = ("t1", "t2", "t3")`, `CLASSIFIERS = ("logistic", "gradient_boosting")`, the seven `TIER_SETS`
    - `tier_set_name(tiers)` (ordered `t1,t2,t3`, joined with `+`), `model_id(classifier, tiers, fs)`
    - `feature_columns(header, tiers)`: duplicate-free ordered union of `tier_columns(header, t)`
    - `validate_tiers(values)` (case-insensitive, lowercased) and `validate_classifiers(values)`: return an error message naming the bad value for empty, out-of-domain (including `oracle`) or duplicate input, else None; shared by the Observer_Agent, the Observer_CLI and `before_tool`
    - `validate_request(data)`: whitelist of keys `task_id`, `tiers`, `classifiers` plus the two validators
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 4.1, 4.2, 5.5, 5.6, 8.2, 8.3, 8.4_

  - [ ]* 4.2 Write property test for feature columns in `tests/test_observer.py`
    - **Property 2: Feature columns exclude every excluded column and equal the single-tier union**
    - Generate headers mixing `t1__`/`t2__`/`t3__`/`oracle__`/`cov__`/identifier/label columns, including `seed` and `condition`
    - **Validates: Requirements 1.1, 1.3, 1.4**

  - [ ]* 4.3 Write property test for the request-key whitelist in `tests/test_observer.py`
    - **Property 4: The request-key whitelist rejects every extra key**
    - **Validates: Requirements 4.1, 4.2**

  - [ ]* 4.4 Write property test for tier and classifier validation in `tests/test_observer.py`
    - **Property 5: Tier and classifier validation**
    - Cover `oracle`, empty lists, duplicates, mixed case and arbitrary strings
    - **Validates: Requirements 5.5, 5.6, 7.5, 7.6, 8.2, 8.3, 8.4**

- [x] 5. Implement the pooled Model_Trainer (`python -m fpv.observer train`)
  - [x] 5.1 Add input reading, checks and pooling in `src/fpv/observer.py`
    - `train` subcommand and `__main__`: repeated `--input CONDITION CSV`; without `--input` read the `CONDITION CSV` lines of `data/labels/observer/inputs.txt`, and exit 1 naming that path and the Training_Data_Script if it is missing; `--seed` defaults to 0; `--out` defaults to `data/models/observer`
    - All checks run before any fit, each exiting 1 with a message: `feature_set_version` differs (input and both versions); `genuine`, `subject`, `split` or `seed` missing or header differs from the first input (input and column); any `split == "test"` row (input); two inputs share a `(condition, split, seed)` among their `controller` rows (both inputs); pool lacks a class or an arm (class or arm); a subject in both train and validation pool rows (subject)
    - Pool every row with `control_mode` in {`controller`, `llm_routed`}, arm in {A, B, C, C'}, `split` in {`train`, `validation`}, tagged with its input's `condition`, in input then file row order; target `genuine == "True"`
    - _Requirements: 2.1, 2.9, 2.11, 2.12, 2.13, 2.14, 2.15, 2.16_

  - [x] 5.2 Add fitting, metrics and bundle writing in `src/fpv/observer.py`
    - For each of the seven Tier_Sets and each Classifier: `feature_columns` from the pool header; CV AUC with `cv_auc`/`gb_auc` on the pool (subject-grouped folds)
    - Holdout_AUC: fit on train-split rows with `design_matrix`, score validation-split rows overall and per `(condition, control_mode, presentation group)` with row counts; presentation group is `"1"`, `">1"` or `"missing"`; a one-class group records `auc: null`
    - Final model: `logistic_estimator`/`gb_estimator` fit on `design_matrix` of all pool rows, including validation rows
    - Control-mode shift for Tier_Sets holding `t1`: lower `t1__ctrl_req_bytes` by 30, `t1__stage_req_bytes` by `30 * t2__hops` and each `t1__<skill>_req_bytes_sum` by `30 * t2__n_<skill>`, score with the final model, record `flip_fraction` and `mean_abs_dp`
    - Write `model.joblib` with `joblib.dump`, then `manifest.json` under `<out>/<fs>/<classifier>/<tier_set_name>/` with the keys of the design's Manifest table (`model_id`, `classifier`, `tier_set`, `tier_set_name`, `feature_columns`, `feature_set_version`, `pipeline_version`, `sklearn_version`, `seed`, `inputs` with path/condition/sha256, `model_sha256`, `composition`, `cv_auc`, `holdout_auc`, `control_mode_shift`)
    - _Requirements: 1.1, 1.2, 1.4, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.10, 6.7_

  - [ ]* 5.3 Write property test for pool selection and Manifest composition in `tests/test_observer_train.py`
    - **Property 9: Pool selection and Manifest composition**
    - Generate small in-memory Training_Inputs with random arm, `control_mode` (including other values), `split`, `seed`, `subject`, Condition; check the pool multiset, the composition counts and sums, and that `holdout_auc.groups` row counts sum to the validation-split pool rows (fit stubbed on the host)
    - **Validates: Requirements 2.1, 2.6, 2.7**

  - [ ]* 5.4 Write property test for the pool guards in `tests/test_observer_train.py`
    - **Property 10: Pool guards fire before any fit**
    - Generate inputs that do or do not hold `split=test` rows, duplicate `controller` `(condition, split, seed)` plans, or subjects in both splits; stub the fit and assert it is never called when a guard fires, and that no guard fires otherwise
    - **Validates: Requirements 2.14, 2.15, 2.16**

  - [ ]* 5.5 Write property test for training determinism in `tests/test_observer_train.py`
    - **Property 7: Training determinism**
    - `importorskip("sklearn")`; small generated inputs with all four arms; two runs into separate dirs give identical `predict_proba` on every pool row
    - **Validates: Requirements 2.10**

  - [ ]* 5.6 Write unit tests for the Model_Trainer in `tests/test_observer_train.py`
    - `importorskip("sklearn")`: 7 × 2 bundles written with complete Manifests; Manifest `cv_auc` equals `cv_auc`/`gb_auc` on the pool; saved model equals a fit on all pool rows; `control_mode_shift` present only for Tier_Sets holding `t1`
    - `--input` overrides `inputs.txt`; missing `inputs.txt` exits 1
    - Host-runnable: one example each for version mismatch, missing column, differing header, single class, missing arm
    - _Requirements: 2.5, 2.7, 2.8, 2.9, 2.11, 2.12, 2.13, 6.7_

- [x] 6. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 7. Serve-time feature building and model loading in `src/fpv/observer.py`
  - [x] 7.1 Implement `read_run(telemetry, task_id, *, deadline_s=10.0)`
    - mmap byte-scan each `*.jsonl` for `b'"<task_id>"'`, JSON-decode only matching lines
    - Keep `kind=="hop"`, `side=="server"`, `rpc_method=="SendMessage"`; pick the most recent (largest `t_start_ns`) non-warm-up controller `verify` hop with this `task_id`
    - Select stage hops with the `reduce` rule: `agent in STAGE_ROLES`, not warm-up, `parent_task_id == task_id`, start inside the controller hop's `[t_start_ns, t_end_ns]`
    - Retry until found or the deadline passes, then return None
    - _Requirements: 3.1, 5.2, 5.8, 5.9_

  - [x] 7.2 Implement `classify_run(ctrl, stages, blobs, bundles, tiers, classifiers)`
    - Row from `run_features(ctrl, stages, blobs)`; vector per Classifier from the Manifest's ordered `feature_columns` via `row_vector` (no column-wide all-missing rule at serve time)
    - `p_genuine = model.predict_proba([x])[0, 1]`; `prediction` is `genuine` when `p_genuine >= 0.5`, else `impostor`
    - Build the Classification (`task_id`, `run_t_wall`, `tiers`, `feature_set_version`, `predictions` in request order with `classifier`, `model_id`, `prediction`, `p_genuine`, `cv_auc`)
    - _Requirements: 3.1, 3.2, 4.3, 5.3, 5.4_

  - [x] 7.3 Implement `load_bundles(root)`
    - Walk `<root>/<FEATURE_SET_VERSION>/`; refuse and log bundles with a mismatched `feature_set_version`, `sklearn_version` or `model_sha256`
    - Return a dict keyed by `(classifier, tier_set_name)`; empty dict with a log line when none load
    - _Requirements: 3.4, 3.5, 3.6, 5.10, 6.4_

  - [ ]* 7.4 Write property test for train/serve parity in `tests/test_observer_serve.py`
    - **Property 1: Train/serve feature-vector parity**
    - Generate hop records in the shape `test_telemetry_features.py` uses, including second and third presentations; write them to a temp Telemetry_Store; compare `read_run` + `run_features` + `row_vector` against the `telemetry_features export` CSV row through `row_vector` (NaN equals NaN), for every Tier_Set and Classifier
    - **Validates: Requirements 2.4, 3.1, 3.2, 3.3**

  - [ ]* 7.5 Write property test for decision independence in `tests/test_observer_serve.py`
    - **Property 3: p_genuine is invariant to the verification decision**
    - `importorskip("sklearn")`; mutate only `status`, `score`, `match` in the controller response body and assert equal `p_genuine`
    - **Validates: Requirements 4.3, 4.4**

  - [ ]* 7.6 Write property test for prediction threshold and ordering in `tests/test_observer_serve.py`
    - **Property 6: Prediction threshold and ordering**
    - `importorskip("sklearn")`; any order of requested Classifiers yields Predictions in that order with `prediction == "genuine"` iff `p_genuine >= 0.5`
    - **Validates: Requirements 5.3, 5.4**

  - [ ]* 7.7 Write unit tests for `load_bundles` in `tests/test_observer_serve.py`
    - Refusal on feature-set version, sklearn version and sha256 mismatch; empty store loads nothing
    - _Requirements: 3.4, 3.5, 3.6, 6.4_

- [x] 8. Wire the Observer_Agent into `fpv.agents.serve`
  - [x] 8.1 Add the `observer` AgentSpec and `make_app` branch in `src/fpv/agents/serve.py`
    - `AGENTS` gains `AgentSpec("observer", ..., {"classify_attempt": ...})`
    - Handler: `validate_request` failure → `invalid_input` rejected; missing bundle → `model_unavailable` failed naming the Model_ID; `read_run` None → `telemetry_not_found` failed; else completed with the Classification artifact
    - Load bundles at startup from `data/models/observer`; `Health` ready only after loading; no LLM import; no A2A client to other agents; own telemetry to `data/telemetry/observer.jsonl` through the existing writer
    - _Requirements: 4.1, 4.2, 4.5, 4.6, 5.1, 5.2, 5.3, 5.5, 5.6, 5.7, 5.8, 5.10, 5.12, 6.3, 6.4_

  - [ ]* 8.2 Write property test for observer hops in `tests/test_telemetry_features.py`
    - **Property 8: Observer hops do not perturb feature rows**
    - Generate a store, add observer hop records with observer task IDs, assert `telemetry_features.reduce` rows are unchanged
    - **Validates: Requirements 5.11**

  - [ ]* 8.3 Write unit tests for the Observer_Agent in `tests/test_agents_serve.py`
    - AgentCard lists `classify_attempt`; `/healthz` not ready before loading
    - Error paths: extra key, bad tier/classifier, missing model, missing telemetry (short deadline)
    - Under `importorskip("sklearn")`: a task with three presentations is classified on the last; end-to-end classification on a recorded fixture store within 5 s
    - _Requirements: 4.2, 5.1, 5.2, 5.5, 5.6, 5.7, 5.8, 5.9, 5.10_

- [x] 9. Implement the Observer_CLI in `src/fpv/agents/observer.py`
  - [x] 9.1 Add the `classify` subcommand with `argparse` under `prog="python -m fpv.agents.observer"`
    - Positional task ID, `--tiers` (one or more, case-insensitive, sent lowercase), `--classifiers` (one or more, default `gradient_boosting`)
    - Validate locally with `validate_tiers`/`validate_classifiers`; on error print `invalid_input` and the bad value, exit non-zero, send nothing
    - Send one Classify_Request through `A2AClient` to `FPV_OBSERVER_URL` (default `http://observer:8080/`) with a 30 s timeout
    - Print per Prediction `classifier`, `prediction`, `p_genuine` to three decimals, `model_id`, `cv_auc`, exit 0; print error code and message on rejected/failed and `observer_unavailable` on timeout, exit non-zero
    - No decision/score/threshold/label argument; no reads under `data/labels`, `data/a2a`, `data/orchestrator`; no message to the Controller_Agent
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9, 8.10_

  - [ ]* 9.2 Write unit tests for the Observer_CLI in `tests/test_observer_cli.py`
    - Monkeypatched `A2AClient`: no send on bad input, uppercase tiers lowercased, output format, error and timeout exit codes
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.6, 8.7, 8.8_

- [x] 10. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 11. Add Observer_Parameters to the Orchestrator
  - [x] 11.1 Extend `verify`, callbacks and `INSTRUCTION` in `src/fpv_orchestrator/agent.py`
    - `verify` gains `observer=False`, `observer_tiers=None`, `observer_classifiers=None` (default `["gradient_boosting"]`), documented in the docstring; pop them before `_present` builds the Controller payload
    - `before_tool` blocks with `guardrail_block` on invalid observer tiers/classifiers when `observer` is true, before any Controller call
    - When `observer` is true, after the Controller returns send one Classify_Request (Controller task ID, tiers, classifiers) through `A2AClient` to `FPV_OBSERVER_URL` (default `http://observer:8080/`) with a 30 s timeout; put the Classification or `{error_code, error}` (`observer_unavailable` on no answer) under the `observer` key, pipeline `status`/`message`/`score`/`threshold` unchanged
    - When `observer` is false return the pre-feature keys and call no observer
    - `after_tool` stashes the Observer_Report in `tool_context.state` beside `LAST`; `after_model` appends it to a substituted reply
    - `INSTRUCTION`: set `observer` only when asked, read tiers/classifiers from the message, report the pipeline result first then the observer's prediction in a separate labeled sentence naming classifier, prediction, `p_genuine` to three decimals and CV AUC
    - _Requirements: 6.5, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 7.10, 7.11_

  - [ ]* 11.2 Write property test for Controller message independence in `tests/test_orchestrator.py`
    - **Property 11: Controller message independent of Observer_Parameters**
    - Reuse the `FakeClient`/monkeypatch pattern; capture the Controller payload and metadata with generated valid Observer_Parameters and with `observer` false
    - **Validates: Requirements 7.3**

  - [ ]* 11.3 Write unit tests for the Orchestrator observer path in `tests/test_orchestrator.py`
    - `observer=false` keys unchanged and no observer call; invalid args blocked before any Controller call; Classification under `observer`; observer error and timeout leave `status`/`message` unchanged; `after_model` appends the report
    - _Requirements: 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 7.11_

- [x] 12. Implement the Training_Data_Script
  - [x] 12.1 Write `scripts/observer_training_data.sh`
    - Copy the structure of `scripts/side_channel_ablations.sh`: `set -euo pipefail`, run from the repo root, `git diff --quiet HEAD -- src configs docker docker-compose.yml` and image `GIT_COMMIT == HEAD` checks, `mkdir -p data/labels/observer`
    - Refuse to start if any target labels file exists, or if `data/labels/llm_routed.jsonl` or `data/labels/observer/llm_routed.jsonl` exists
    - Per Condition (R0 `0 0`, R1 `8192 0`, R2 `8192 1000`): export `FPV_PAD_BYTES`/`FPV_MATCHER_MIN_LATENCY_MS`, `docker compose up -d --wait`; a2a train runs for each of `OBSERVER_EXTRA_SEEDS` (default `43 44`) and one validation seed-42 run, all `--per-arm 300 --continue-rejected`; `llm_routed` with `--per-arm ${OBSERVER_LLM_PER_ARM:-25}` over `data/labels/ablation_<C>.jsonl` and over the validation labels, `mv`-ing each `llm_routed.jsonl` to `data/labels/observer/<C>_<plan>.llm_routed.jsonl` right after the run
    - Reset to R0 settings, export one CSV per labels file (12 total, `train_s42` from the existing `ablation_<C>.jsonl`) to `data/labels/observer/features_<C>_<plan>.csv`, then write `inputs.txt` last with one `CONDITION CSV` line each
    - Use only `train` and `validation`; write nothing outside `data/labels/observer/` except the temporary `llm_routed.jsonl`
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7_

  - [ ]* 12.2 Write a dry-run test for the script in `tests/test_observer_training_data.py`
    - `shellcheck` when available; stub `docker` and `git` on `PATH` in a temp repo copy; assert the refuse-to-overwrite and `llm_routed.jsonl` guards, the 9 a2a + 6 `llm_routed` command lines, the moves and the 12 `inputs.txt` lines
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7_

- [x] 13. Deployment wiring
  - [x] 13.1 Update `docker-compose.yml`
    - New `observer` service reusing the `x-agent` anchor: command `python -m fpv.agents.serve observer`, `a2a` network only, mounts `./data/telemetry` read-write (only `observer.jsonl` is written), `./data/models:ro`, `./src:ro`, `./configs:ro`
    - Orchestrator service gains `FPV_OBSERVER_URL: http://observer:8080/`
    - Harness service gains a writable `./data/models:/app/data/models` mount so `python -m fpv.observer train` can write bundles
    - _Requirements: 6.1, 6.2, 6.3, 6.5_

  - [x] 13.2 Add `data/models/` to `.gitignore`
    - _Requirements: 2.17_

  - [ ]* 13.3 Write a compose config test in `tests/test_compose.py`
    - Parse `docker-compose.yml`: the observer service mounts `data/models` read-only and `data/telemetry` read-write, is on `a2a` only, has `restart: unless-stopped` and the `/healthz` healthcheck; the harness mounts `data/models` writable
    - _Requirements: 6.1, 6.2_

- [x] 14. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 15. MANUAL OPERATOR STEP - Generate training data and train the models (not run by the agent)
  - Long-running and costly: roughly 11-18 h unattended (9 a2a runs ≈ 7.5 h plus 6 `llm_routed` runs of 600 scripted Gemini conversations ≈ 3-10 h, plus 12 exports), and the `llm_routed` runs spend Gemini model tokens. The agent must not start it; the operator runs it and reports back
  - Commit all changes and rebuild the image first (the script refuses uncommitted changes or a stale `GIT_COMMIT`)
  - Run `scripts/observer_training_data.sh` from the repository root; a partial rerun needs the finished labels files moved away
  - Then run `docker compose run --rm -T --no-deps harness python -m fpv.observer train` and confirm 14 bundles under `data/models/observer/fs1/`
  - _Requirements: 2.8, 2.9, 6.7, 9.1, 9.2, 9.3, 9.4, 9.6_

- [x] 16. Documentation
  - [x] 16.1 Update `README.md`
    - Training_Data_Script command and its runtime and token cost, training command, start command, example ADK prompt ("verify with observer, tiers T1+T2, classifier gradient boosting"), and `python -m fpv.agents.client verify` followed by `python -m fpv.agents.observer classify <task_id> --tiers t1 t2`
    - Known limits: train-split and validation-split subjects only, test split never used; Conditions R0, R1 and R2 only; multi-presentation training Runs re-present the same probe image
    - Control-mode shift (a)-(e) of Requirement 6.7, quoting each `t1`-holding Model_ID's `flip_fraction` and `mean_abs_dp` from its Manifest (requires task 15's output)
    - _Requirements: 6.6, 6.7, 8.11_

- [x] 17. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- sklearn-dependent tests (2.2 partly, 5.5, 5.6 partly, 7.5, 7.6, 7.7, 8.3 partly) use `pytest.importorskip("sklearn")` and run in the `fpv-toolchain:phase1` container; the other tests run on the host
- Task 15 is a manual operator step (≈11-18 h, Gemini token cost); the agent stops at it and waits for the operator. Task 16.1 needs its Manifests for the measured shift values
- Each task references specific requirements for traceability; property tests map to design Properties 1-12

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1", "3.1", "4.1"] },
    { "id": 2, "tasks": ["2.2", "3.2", "4.2"] },
    { "id": 3, "tasks": ["4.3", "5.1"] },
    { "id": 4, "tasks": ["4.4", "5.2"] },
    { "id": 5, "tasks": ["5.3"] },
    { "id": 6, "tasks": ["5.4"] },
    { "id": 7, "tasks": ["5.5"] },
    { "id": 8, "tasks": ["5.6"] },
    { "id": 9, "tasks": ["6"] },
    { "id": 10, "tasks": ["7.1"] },
    { "id": 11, "tasks": ["7.2"] },
    { "id": 12, "tasks": ["7.3"] },
    { "id": 13, "tasks": ["7.4"] },
    { "id": 14, "tasks": ["7.5"] },
    { "id": 15, "tasks": ["7.6"] },
    { "id": 16, "tasks": ["7.7", "8.1", "9.1"] },
    { "id": 17, "tasks": ["8.2", "8.3", "9.2"] },
    { "id": 18, "tasks": ["10"] },
    { "id": 19, "tasks": ["11.1", "12.1", "13.1", "13.2"] },
    { "id": 20, "tasks": ["11.2", "12.2", "13.3"] },
    { "id": 21, "tasks": ["11.3"] },
    { "id": 22, "tasks": ["14"] },
    { "id": 23, "tasks": ["15"] },
    { "id": 24, "tasks": ["16.1"] },
    { "id": 25, "tasks": ["17"] }
  ]
}
```
