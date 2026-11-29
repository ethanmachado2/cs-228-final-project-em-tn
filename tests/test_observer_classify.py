"""classify_run with a stub model: request order, threshold, row_vector input (Req 3.2, 5.3, 5.4)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fpv import observer as O
from fpv.telemetry_features import FEATURE_SET_VERSION, row_vector, run_features
from tests.test_telemetry_features import hop

MS = 1_000_000


class Stub:
    def __init__(self, p: float):
        self.p, self.seen = p, []

    def predict_proba(self, X):
        self.seen.append(X)
        return np.array([[1 - self.p, self.p]])


def _bundle(clf: str, cols: list[str], p: float, cv: float) -> O.Bundle:
    return O.Bundle(Stub(p), {"model_id": O.model_id(clf, ["t1", "t2"], FEATURE_SET_VERSION),
                              "feature_columns": cols, "cv_auc": cv})


def test_classify_run(tmp_path):
    ctrl = hop("controller", "verify", 0, 100 * MS, data={"status": "MATCH", "score": 296})
    stages = [hop("matcher", "match", 10 * MS, 20 * MS, parent="T1", data={"score": 296})]
    row = run_features(ctrl, stages, tmp_path)
    cols = O.feature_columns(list(row), ["t1", "t2"])  # includes NaN cells (no quality/extract hops)
    bundles = {("logistic", "t1+t2"): _bundle("logistic", cols, 0.5, 0.7),
               ("gradient_boosting", "t1+t2"): _bundle("gradient_boosting", cols, 0.49, None)}
    out = O.classify_run(ctrl, stages, tmp_path, bundles, ["T2", "t1"], ["gradient_boosting", "logistic"])
    assert out["task_id"] == "T1" and out["run_t_wall"] == ctrl["t_wall"]
    assert out["tiers"] == ["t1", "t2"] and out["feature_set_version"] == FEATURE_SET_VERSION
    assert [(p["classifier"], p["prediction"]) for p in out["predictions"]] == \
        [("gradient_boosting", "impostor"), ("logistic", "genuine")]
    assert out["predictions"][1]["model_id"] == "logistic-t1+t2-fs1" and out["predictions"][1]["cv_auc"] == 0.7
    for clf in O.CLASSIFIERS:
        [X] = bundles[(clf, "t1+t2")].model.seen
        assert len(X) == 1 and all(a == b or (math.isnan(a) and math.isnan(b))
                                   for a, b in zip(X[0], row_vector(row, cols, clf), strict=True))


def test_missing_bundle_names_model_id(tmp_path):
    ctrl = hop("controller", "verify", 0, 100 * MS)
    with pytest.raises(O.ModelUnavailable) as e:
        O.classify_run(ctrl, [], tmp_path, {}, ["t3"], ["logistic"])
    assert e.value.model_id == "logistic-t3-fs1" and "logistic-t3-fs1" in str(e.value)
