# Observer model AUCs (fs1)

Written by `python -m fpv.observer report` from 14 `manifest.json` files. Models trained at pipeline_version 0.1.0+gc3015a9, seed 0, on 14922 pool rows from 510 subjects.

CV AUC: subject-grouped stratified 5-fold CV on the whole pool. Holdout AUC: fit on the train split, scored on the validation split. Per-condition columns: validation rows with control_mode `controller` and presentation_group `1`. Flip fraction: `control_mode_shift` (t1 tier sets only).

| Model_ID | CV AUC | Holdout AUC | Holdout R0 | Holdout R1 | Holdout R2 | Flip fraction |
|---|---|---|---|---|---|---|
| `gradient_boosting-t1-fs1` | 0.882 | 0.883 | 0.999 | 0.901 | 0.507 | 0.0023 |
| `gradient_boosting-t2-fs1` | 0.500 | 0.500 | 0.503 | 0.503 | 0.503 | - |
| `gradient_boosting-t3-fs1` | 0.500 | 0.496 | 0.498 | 0.498 | 0.498 | - |
| `gradient_boosting-t1+t2-fs1` | 0.882 | 0.883 | 0.999 | 0.901 | 0.507 | 0.0023 |
| `gradient_boosting-t1+t3-fs1` | 0.893 | 0.892 | 0.998 | 0.927 | 0.512 | 0.0008 |
| `gradient_boosting-t2+t3-fs1` | 0.506 | 0.500 | 0.502 | 0.502 | 0.502 | - |
| `gradient_boosting-t1+t2+t3-fs1` | 0.892 | 0.892 | 0.998 | 0.927 | 0.512 | 0.0008 |
| `logistic-t1-fs1` | 0.565 | 0.562 | 0.707 | 0.659 | 0.496 | 0.0088 |
| `logistic-t2-fs1` | 0.500 | 0.500 | 0.503 | 0.503 | 0.503 | - |
| `logistic-t3-fs1` | 0.500 | 0.516 | 0.511 | 0.511 | 0.511 | - |
| `logistic-t1+t2-fs1` | 0.566 | 0.564 | 0.717 | 0.651 | 0.497 | 0.0105 |
| `logistic-t1+t3-fs1` | 0.558 | 0.563 | 0.700 | 0.674 | 0.506 | 0.0004 |
| `logistic-t2+t3-fs1` | 0.499 | 0.513 | 0.512 | 0.512 | 0.512 | - |
| `logistic-t1+t2+t3-fs1` | 0.559 | 0.566 | 0.707 | 0.672 | 0.506 | 0.0022 |

![CV and holdout AUC per tier set](auc.png)
