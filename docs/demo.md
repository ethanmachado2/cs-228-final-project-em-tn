# Observer demo: R0, R1, R2 from the CLI, then the ADK UI

Two verify attempts per condition, each classified by the observer from its telemetry alone:

| Condition | Setting | What it shows |
|---|---|---|
| R0 raw | no mitigation | the observer separates genuine from impostor |
| R1 padding | `FPV_PAD_BYTES=8192` | sizes hidden, matcher timing still leaks |
| R2 padding + constant timing | R1 plus `FPV_MATCHER_MIN_LATENCY_MS=1000` | the observer is at chance |

Both attempts claim subject 1, Left index. The genuine probe is an altered image of that finger
(arm C). The impostor probe is subject 3's real Left index (arm B). The observer uses
`gradient_boosting` on tiers `t1 t2 t3`.

Every command below is pasted and run on its own, so the audience sees each request and its full
response. Run them from the repository root in one terminal, because `export` sets the condition
for that shell. Each `verify` prints a JSON result whose first line is `"task_id"`. Copy that value
into the `classify` command that follows it, in place of `<task_id>`. Each command takes 3-7 s, and
each condition switch takes 7-17 s, so the CLI part runs about 3 minutes.

## 0. Start and enroll

```bash
docker compose up -d --wait
```

The observer loads its 14 bundles at startup. Enroll the claimed finger. This writes a new
template version for subject 1 and prints `"status": "ENROLLED"`:

```bash
docker compose run --rm harness python -m fpv.agents.client enroll data/raw/Real/1__M_Left_index_finger.BMP 1 Left index
```

## 1. R0 raw

```bash
export FPV_PAD_BYTES=0 FPV_MATCHER_MIN_LATENCY_MS=0
docker compose up -d --wait
```

Genuine attempt:

```bash
docker compose run --rm harness python -m fpv.agents.client verify data/raw/Altered/Altered-Easy/1__M_Left_index_finger_CR.BMP 1 Left index
```

```bash
docker compose run --rm harness python -m fpv.agents.observer classify <task_id> --tiers t1 t2 t3
```

Impostor attempt:

```bash
docker compose run --rm harness python -m fpv.agents.client verify data/raw/Real/3__M_Left_index_finger.BMP 1 Left index
```

```bash
docker compose run --rm harness python -m fpv.agents.observer classify <task_id> --tiers t1 t2 t3
```

## 2. R1 padding

```bash
export FPV_PAD_BYTES=8192 FPV_MATCHER_MIN_LATENCY_MS=0
docker compose up -d --wait
```

Then run the same four commands as in R0: genuine verify, classify, impostor verify, classify.

## 3. R2 padding + constant matcher timing

```bash
export FPV_PAD_BYTES=8192 FPV_MATCHER_MIN_LATENCY_MS=1000
docker compose up -d --wait
```

Then run the same four commands again.

## 4. Back to R0

```bash
export FPV_PAD_BYTES=0 FPV_MATCHER_MIN_LATENCY_MS=0 && docker compose up -d --wait
```

## 5. ADK UI: one verify with observer

Run this after the reset to R0 above. The orchestrator itself is never padded,
but the agents behind it run whatever condition was exported last.

1. Open http://127.0.0.1:8000 and pick `fpv_orchestrator`.
2. Attach `data/raw/Altered/Altered-Easy/1__M_Left_index_finger_CR.BMP` with the upload button and
   send:

   ```text
   Verify with observer, tiers T1+T2. I claim user 1, Left index finger.
   ```

3. The agent replies "Please confirm: user 1, Left index. Reply yes to continue." Send `yes`.

Expected reply (measured):

> The verification result is Match. Observer's prediction: gradient_boosting predicted genuine
> with p_genuine of 0.999 and cv_auc of 0.882204827161645.

In the event panel, the `verify` call carries `observer: true` and `observer_tiers: ["t1", "t2"]`.
Gemini words the reply a little differently each time; the status, the prediction and p_genuine
come from the tools and do not change. Adding ", classifier logistic and gradient boosting" to the
message also returns `logistic`. For this same genuine probe that answer was `impostor` at
p_genuine 0.481, which matches logistic's weak CV AUC of 0.566. Leave it out unless you want to show
that weakness.

## Expected output (measured)

The pipeline result is the same in every condition: genuine `MATCH` (score 296, threshold 43) and
impostor `NO_MATCH` (score 15). The observer's `p_genuine`:

| Condition | genuine | impostor |
|---|---|---|
| R0 | 0.999 (genuine), in all three runs | 0.004-0.008 (impostor), in all three runs |
| R1 | 0.972 and 0.946 (genuine) | 0.955 (wrong: genuine) and 0.164 (impostor) |
| R2 | 0.511 and 0.519 | 0.513 and 0.505 |

- R1 varies from run to run because only matcher timing still leaks, and a single run's timing is
  noisy. Its holdout AUC is 0.927 against 0.998 in R0. Rerun the R1 verify and classify commands if
  you want both R1 attempts right, and say on camera that R1 is weaker but not safe.
- In R2 both attempts land near 0.51. Both are labeled genuine because the cut is at 0.5, so read
  the probability, not the label. The R2 holdout AUC is 0.512, which is chance.

## What to say about limits

- Subjects 1 and 3 are train-split subjects, so the observer saw their traffic in training. The
  holdout AUCs above come from validation-split subjects and are the numbers to quote for
  generalization. The test split was never used.
- The demo runs through `python -m fpv.agents.client` without `--trial-id`. Its controller request
  is 58 bytes smaller than any training run in R0 (see
  [observer_training.md, Known limits](observer_training.md#known-limits)). The R0 result above is
  correct despite that gap.
- The demo writes only new lines at the end of `data/telemetry/*.jsonl`. These lines carry no
  `trial_id`, so they never join a training row. The enroll step adds a template version to the
  controller's store in `data/a2a/`. The demo does not touch `data/labels/` or `data/models/`.
