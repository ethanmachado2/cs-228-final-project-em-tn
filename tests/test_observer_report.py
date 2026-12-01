"""`python -m fpv.observer report`: AUC table and plot from Model_Bundle manifests."""
from __future__ import annotations

import json

from fpv import observer as O


def _manifest(clf: str, tiers: list[str], cv: float, shift: bool) -> dict:
    m = {"model_id": O.model_id(clf, tiers, "fs1"), "classifier": clf, "tier_set": tiers,
         "tier_set_name": O.tier_set_name(tiers), "pipeline_version": "0.1.0+gabc", "seed": 0,
         "composition": {"rows": 10, "n_subjects": 3}, "cv_auc": cv,
         "holdout_auc": {"auc": 0.7, "rows": 4, "groups": [
             {"condition": "R0", "control_mode": "controller", "presentation_group": "1", "auc": 0.9, "rows": 2},
             {"condition": "R0", "control_mode": "controller", "presentation_group": ">1", "auc": 0.1, "rows": 1},
             {"condition": "R1", "control_mode": "llm_routed", "presentation_group": "1", "auc": 0.2, "rows": 1}]}}
    if shift:
        m["control_mode_shift"] = {"flip_fraction": 0.00123, "mean_abs_dp": 0.0}
    return m


def test_render_report_rows_and_columns():
    md = O.render_report([_manifest("logistic", ["t2"], 0.5, False),
                          _manifest("gradient_boosting", ["t1"], None, True)])
    rows = [line for line in md.splitlines() if line.startswith("| `")]
    # gradient_boosting sorts first; R0 takes only the controller / presentation 1 group, R1 has none
    assert rows[0] == "| `gradient_boosting-t1-fs1` | n/a | 0.700 | 0.900 | n/a | n/a | 0.0012 |"
    assert rows[1] == "| `logistic-t2-fs1` | 0.500 | 0.700 | 0.900 | n/a | n/a | - |"
    assert "0.1.0+gabc" in md and "seed 0" in md


def test_report_writes_files_and_fails_without_manifests(tmp_path):
    out = tmp_path / "out"
    assert O.main(["report", "--models", str(tmp_path / "models"), "--out", str(out)]) == 1
    d = tmp_path / "models" / "fs1" / "logistic" / "t1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps(_manifest("logistic", ["t1"], 0.6, True)))
    assert O.main(["report", "--models", str(tmp_path / "models"), "--out", str(out)]) == 0
    assert (out / "auc.png").stat().st_size > 0 and "logistic-t1-fs1" in (out / "report.md").read_text()
