"""Observer models: tier sets, feature columns and request validation.

Pure helpers shared by the Model_Trainer, the Observer_Agent, the Observer_CLI and the
Orchestrator ``before_tool`` callback. Importable without scikit-learn.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import mmap
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from fpv.telemetry_features import (FEATURE_SET_VERSION, SKILLS, STAGE_ROLES, _num, cv_auc, design_matrix, gb_auc,
                                    gb_estimator, logistic_estimator, row_vector, run_features, tier_columns)

TIERS = ("t1", "t2", "t3")
CLASSIFIERS = ("logistic", "gradient_boosting")
TIER_SETS = tuple(c for n in range(1, len(TIERS) + 1) for c in combinations(TIERS, n))
REQUEST_KEYS = ("task_id", "tiers", "classifiers")


def _canonical(tiers: Iterable[str]) -> list[str]:
    chosen = {t.lower() for t in tiers}
    return [t for t in TIERS if t in chosen]


def tier_set_name(tiers: Iterable[str]) -> str:
    return "+".join(_canonical(tiers))


def model_id(classifier: str, tiers: Iterable[str], fs: str) -> str:
    return f"{classifier}-{tier_set_name(tiers)}-{fs}"


def feature_columns(header: Sequence[str], tiers: Iterable[str]) -> list[str]:
    # canonical t1,t2,t3 order so every caller builds the same column order for one Tier_Set
    return list(dict.fromkeys(c for t in _canonical(tiers) for c in tier_columns(header, t)))


def _validate(values: Any, domain: Sequence[str], kind: str, fold_case: bool) -> str | None:
    if not isinstance(values, (list, tuple)) or not values:
        return f"{kind} must be a non-empty list of {', '.join(domain)}"
    seen: set[str] = set()
    for v in values:
        if not isinstance(v, str):
            return f"invalid {kind[:-1]} {v!r}: expected one of {', '.join(domain)}"
        key = v.lower() if fold_case else v
        if key not in domain:
            return f"invalid {kind[:-1]} {v!r}: expected one of {', '.join(domain)}"
        if key in seen:
            return f"duplicate {kind[:-1]} {v!r}"
        seen.add(key)
    return None


def validate_tiers(values: Any) -> str | None:
    """Error message naming the bad value, or None. Case-insensitive; callers send ``v.lower()``."""
    return _validate(values, TIERS, "tiers", fold_case=True)


def validate_classifiers(values: Any) -> str | None:
    return _validate(values, CLASSIFIERS, "classifiers", fold_case=False)


def validate_request(data: Any) -> str | None:
    if not isinstance(data, dict):
        return "request data must be an object with keys task_id, tiers, classifiers"
    extra = sorted(str(k) for k in data if k not in REQUEST_KEYS)
    if extra:
        return f"unexpected request key(s): {', '.join(extra)}"
    task_id = data.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        return "task_id must be a non-empty string"
    return validate_tiers(data.get("tiers")) or validate_classifiers(data.get("classifiers"))


# --------------------------------------------------------------------------- Model_Trainer inputs

INPUTS_FILE = Path("data/labels/observer/inputs.txt")
TRAINING_DATA_SCRIPT = "scripts/observer_training_data.sh"
REQUIRED_COLUMNS = ("genuine", "subject", "split", "seed")
POOL_MODES = ("controller", "llm_routed")
ARMS = ("A", "B", "C", "C'")
POOL_SPLITS = ("train", "validation")


class TrainError(Exception):
    """A Training_Input or Training_Pool check failed; ``main`` prints it and exits 1."""


@dataclass
class TrainingInput:
    condition: str
    path: Path
    header: list[str]
    rows: list[dict[str, str]]


def read_inputs_file(path: Path = INPUTS_FILE) -> list[tuple[str, Path]]:
    if not path.is_file():
        raise TrainError(f"{path} not found: run {TRAINING_DATA_SCRIPT} first, or pass --input CONDITION CSV")
    pairs = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise TrainError(f"{path}:{n}: expected 'CONDITION CSV', got {line!r}")
        pairs.append((parts[0], Path(parts[1])))
    return pairs


def read_input(condition: str, path: Path) -> TrainingInput:
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            r = csv.DictReader(fh)
            rows = list(r)
            header = list(r.fieldnames or [])
    except OSError as e:
        raise TrainError(f"{path}: cannot read Training_Input: {e}") from e
    return TrainingInput(condition, path, header, rows)


def check_inputs(inputs: Sequence[TrainingInput]) -> None:
    """Per-input checks (Req 2.11, 2.12, 2.14) and the duplicate trial-plan check (Req 2.15)."""
    if not inputs:
        raise TrainError("no Training_Input given")
    first = inputs[0]
    for inp in inputs:
        for c in REQUIRED_COLUMNS:
            if c not in inp.header:
                raise TrainError(f"{inp.path}: missing column {c!r}")
        if inp.header != first.header:
            diff = next((c for c in first.header if c not in inp.header), None) \
                or next((c for c in inp.header if c not in first.header), None) \
                or next(a for a, b in zip(inp.header, first.header) if a != b)
            raise TrainError(f"{inp.path}: header differs from {first.path} at column {diff!r}")
        for r in inp.rows:
            if r.get("feature_set_version") != FEATURE_SET_VERSION:
                raise TrainError(f"{inp.path}: feature_set_version {r.get('feature_set_version')!r}, "
                                 f"expected {FEATURE_SET_VERSION!r}")
        if any(r["split"] == "test" for r in inp.rows):
            raise TrainError(f"{inp.path}: holds split=test rows; the test split is never used for training")
    plans = [{(inp.condition, r["split"], r["seed"]) for r in inp.rows if r.get("control_mode") == "controller"}
             for inp in inputs]
    for (i, a), (j, b) in combinations(enumerate(plans), 2):
        shared = a & b
        if shared:
            c, s, seed = sorted(shared)[0]
            raise TrainError(f"{inputs[i].path} and {inputs[j].path} both hold controller rows for "
                             f"condition {c}, split {s}, seed {seed}")


def build_pool(inputs: Sequence[TrainingInput]) -> list[dict[str, str]]:
    """Req 2.1: selected rows tagged with their Condition, in input then file row order."""
    return [{**r, "condition": inp.condition} for inp in inputs for r in inp.rows
            if r.get("control_mode") in POOL_MODES and r.get("arm") in ARMS and r["split"] in POOL_SPLITS]


def pool_target(pool: Sequence[dict[str, str]]) -> list[int]:
    return [int(r["genuine"] == "True") for r in pool]


def check_pool(pool: Sequence[dict[str, str]]) -> None:
    """Req 2.13 (classes and arms) and Req 2.16 (train/validation subjects disjoint)."""
    y = set(pool_target(pool))
    for cls, name in ((1, "genuine"), (0, "impostor")):
        if cls not in y:
            raise TrainError(f"Training_Pool holds no {name} row (class genuine={cls == 1})")
    arms = {r["arm"] for r in pool}
    for a in ARMS:
        if a not in arms:
            raise TrainError(f"Training_Pool holds no row of arm {a}")
    train = {r["subject"] for r in pool if r["split"] == "train"}
    both = sorted(train & {r["subject"] for r in pool if r["split"] == "validation"})
    if both:
        raise TrainError(f"subject {both[0]} appears in both train and validation rows")


FitFn = Callable[[Sequence[TrainingInput], list[dict[str, str]], list[int], int, Path], None]


SHIFT_BYTES = 30  # metadata bytes per hop a live Run lacks versus the llm_routed training Runs (Req 6.7c)


def presentation_group(row: dict[str, Any]) -> str:
    n = _num(row.get("t2__presentation_no"))
    return "missing" if math.isnan(n) else "1" if n == 1 else ">1"


def composition(pool: Sequence[dict[str, str]], y: Sequence[int]) -> dict[str, Any]:
    def count(values: Iterable[str]) -> dict[str, int]:
        return dict(sorted(Counter(values).items()))

    return {
        "rows": len(pool),
        "per_arm": count(r["arm"] for r in pool),
        "per_class": count("genuine" if v else "impostor" for v in y),
        "per_condition": count(r["condition"] for r in pool),
        "per_control_mode": count(r["control_mode"] for r in pool),
        "per_presentation_no": count("missing" if math.isnan(n) else str(int(n))
                                    for n in (_num(r.get("t2__presentation_no")) for r in pool)),
        "per_split": count(r["split"] for r in pool),
        "per_seed": count(r["seed"] for r in pool),
        "n_subjects": len({r["subject"] for r in pool}),
    }


def shifted_row(row: dict[str, Any]) -> dict[str, Any]:
    """The row with every request size lowered by SHIFT_BYTES per hop (Req 6.7e)."""
    out = dict(row)

    def lower(col: str, hops: Any) -> None:
        if col in out:
            out[col] = _num(out[col]) - SHIFT_BYTES * _num(hops)

    lower("t1__ctrl_req_bytes", 1)
    lower("t1__stage_req_bytes", row.get("t2__hops"))
    for s in SKILLS:
        lower(f"t1__{s}_req_bytes_sum", row.get(f"t2__n_{s}"))
    return out


def _finite(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_bundles(inputs: Sequence[TrainingInput], pool: list[dict[str, str]], y: list[int],
                seed: int, out: Path) -> None:
    """Fit, score and write one Model_Bundle per Tier_Set and Classifier (Req 2.2-2.8, 6.7e)."""
    import joblib
    import numpy as np
    import sklearn
    from sklearn.metrics import roc_auc_score

    from fpv.config import pipeline_version

    def matrix(rows: Sequence[dict[str, Any]], cols: Sequence[str], clf: str) -> Any:
        # scoring matrix: plain row_vector as at serve time; the fitted imputer handles NaN
        return np.array([row_vector(r, cols, clf) for r in rows], dtype=float).reshape(len(rows), len(cols))

    def auc(yy: Sequence[int], p: Any) -> float | None:
        return float(roc_auc_score(yy, p)) if len(set(yy)) == 2 else None

    y_arr = np.asarray(y)
    train_idx = [i for i, r in enumerate(pool) if r["split"] == "train"]
    val_idx = [i for i, r in enumerate(pool) if r["split"] == "validation"]
    train_rows = [pool[i] for i in train_idx]
    val_rows, y_val = [pool[i] for i in val_idx], y_arr[val_idx]
    groups: dict[tuple[str, str, str], list[int]] = {}
    for k, r in enumerate(val_rows):
        groups.setdefault((r["condition"], r["control_mode"], presentation_group(r)), []).append(k)
    shifted = [shifted_row(r) for r in pool]
    provenance = {
        "feature_set_version": FEATURE_SET_VERSION, "pipeline_version": pipeline_version(),
        "sklearn_version": sklearn.__version__, "seed": seed,
        "inputs": [{"path": str(i.path), "condition": i.condition, "sha256": _sha256(i.path)} for i in inputs],
    }
    comp = composition(pool, y)
    header = inputs[0].header
    for tiers in TIER_SETS:
        cols = feature_columns(header, tiers)
        for clf in CLASSIFIERS:
            build, cv = (logistic_estimator, cv_auc) if clf == "logistic" else (gb_estimator, gb_auc)
            p_val = None  # no holdout model without validation rows or with a one-class train split
            if val_rows and len(set(y_arr[train_idx])) == 2:
                p_val = build(seed).fit(design_matrix(train_rows, cols, clf), y_arr[train_idx]) \
                    .predict_proba(matrix(val_rows, cols, clf))[:, 1]
            holdout = {
                "auc": None if p_val is None else auc(list(y_val), p_val), "rows": len(val_rows),
                "groups": [{"condition": c, "control_mode": m, "presentation_group": g,
                            "auc": None if p_val is None else auc(list(y_val[ks]), p_val[ks]), "rows": len(ks)}
                           for (c, m, g), ks in sorted(groups.items())],
            }
            model = build(seed).fit(design_matrix(pool, cols, clf), y_arr)
            manifest: dict[str, Any] = {
                "model_id": model_id(clf, tiers, FEATURE_SET_VERSION), "classifier": clf,
                "tier_set": list(tiers), "tier_set_name": tier_set_name(tiers), "feature_columns": cols,
                **provenance, "model_sha256": None, "composition": comp,
                "cv_auc": _finite(cv(pool, y, cols, seed)), "holdout_auc": holdout,
            }
            if "t1" in tiers:
                p0 = model.predict_proba(matrix(pool, cols, clf))[:, 1]
                p1 = model.predict_proba(matrix(shifted, cols, clf))[:, 1]
                manifest["control_mode_shift"] = {"flip_fraction": float(np.mean((p0 >= 0.5) != (p1 >= 0.5))),
                                                  "mean_abs_dp": float(np.mean(np.abs(p1 - p0)))}
            d = out / FEATURE_SET_VERSION / clf / tier_set_name(tiers)
            d.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, d / "model.joblib")
            manifest["model_sha256"] = _sha256(d / "model.joblib")
            (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def train(inputs: Sequence[TrainingInput], seed: int = 0, out: Path = Path("data/models/observer"),
          fit: FitFn | None = None) -> list[dict[str, str]]:
    """Run every check, then ``fit`` once. Returns the pool. ``fit`` is stubbable for tests."""
    check_inputs(inputs)
    pool = build_pool(inputs)
    check_pool(pool)
    (fit or fit_bundles)(inputs, pool, pool_target(pool), seed, out)
    return pool


def _task_hops(telemetry: Path, task_id: str) -> list[dict[str, Any]]:
    """`read_hops` filtering, applied only to the JSONL lines that contain ``"<task_id>"``."""
    needle = json.dumps(task_id).encode()
    hops = []
    for path in sorted(Path(telemetry).glob("*.jsonl")):
        with open(path, "rb") as fh:
            if os.fstat(fh.fileno()).st_size == 0:  # mmap rejects empty files
                continue
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                i = mm.find(needle)
                while i != -1:
                    start = mm.rfind(b"\n", 0, i) + 1
                    end = mm.find(b"\n", i)
                    end = len(mm) if end == -1 else end
                    try:
                        rec = json.loads(mm[start:end])
                    except ValueError:  # a line still being appended
                        rec = {}
                    if rec.get("kind") == "hop" and rec.get("side") == "server" and rec.get("rpc_method") == "SendMessage":
                        hops.append(rec)
                    i = mm.find(needle, end)
    return hops


def read_run(telemetry: Path, task_id: str, *, deadline_s: float = 10.0,
             poll_s: float = 0.2) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """(controller hop, stage hops) of the last non-warm-up ``verify`` Run of ``task_id``, for
    ``run_features(ctrl, stages, telemetry / "blobs")``; None if absent at the deadline (Req 5.8)."""
    deadline = time.monotonic() + deadline_s
    while True:
        hops = _task_hops(telemetry, task_id)
        ctrls = [h for h in hops if h.get("agent") == "controller" and h.get("skill") == "verify"
                 and not h.get("warmup") and h.get("task_id") == task_id]
        if ctrls:
            c = max(ctrls, key=lambda h: h["t_start_ns"])  # last presentation (Req 5.2)
            # the `reduce` stage-hop rule (Req 3.1)
            stages = [h for h in hops if h.get("agent") in STAGE_ROLES and not h.get("warmup")
                      and h.get("parent_task_id") == task_id and c["t_start_ns"] <= h["t_start_ns"] <= c["t_end_ns"]]
            return c, stages
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_s)


@dataclass
class Bundle:
    """One loaded Model_Bundle: the fitted estimator and its Manifest dict (``load_bundles`` values)."""
    model: Any
    manifest: dict[str, Any]


class ModelUnavailable(Exception):
    """No Bundle is loaded for a requested Classifier and Tier_Set (handler maps it to ``model_unavailable``)."""

    def __init__(self, model_id: str):
        super().__init__(f"model {model_id} is not loaded")
        self.model_id = model_id


def load_bundles(root: Path = Path("data/models/observer")) -> dict[tuple[str, str], Bundle]:
    """Every valid bundle under ``<root>/<FEATURE_SET_VERSION>/``; refused ones are logged (Req 3.4-3.6, 6.4)."""
    log = logging.getLogger(__name__)
    bundles: dict[tuple[str, str], Bundle] = {}
    base = Path(root) / FEATURE_SET_VERSION
    sk_version = None
    for mpath in sorted(base.glob("*/*/manifest.json")):
        d = mpath.parent
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            key = (manifest["classifier"], manifest["tier_set_name"])
            fs, want_sha, want_sk = manifest["feature_set_version"], manifest["model_sha256"], manifest["sklearn_version"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("refusing bundle %s: unreadable manifest: %s", d, e)
            continue
        if fs != FEATURE_SET_VERSION:
            log.warning("refusing bundle %s: feature_set_version %r, expected %r", d, fs, FEATURE_SET_VERSION)
            continue
        if sk_version is None:
            import sklearn  # lazy: the module stays importable without scikit-learn
            sk_version = sklearn.__version__
        if want_sk != sk_version:
            log.warning("refusing bundle %s: sklearn_version %r, installed %r", d, want_sk, sk_version)
            continue
        try:
            data = (d / "model.joblib").read_bytes()
        except OSError as e:
            log.warning("refusing bundle %s: cannot read model.joblib: %s", d, e)
            continue
        got_sha = hashlib.sha256(data).hexdigest()
        if got_sha != want_sha:  # checked before unpickling: never load an unverified pickle
            log.warning("refusing bundle %s: model sha256 %s, manifest records %s", d, got_sha, want_sha)
            continue
        import io

        import joblib
        bundles[key] = Bundle(joblib.load(io.BytesIO(data)), manifest)
    if bundles:
        log.warning("loaded %d observer model bundle(s) from %s", len(bundles), base)
    else:
        log.warning("no observer models loaded from %s; every request will get model_unavailable", base)
    return bundles


def classify_run(ctrl: dict[str, Any], stages: Sequence[dict[str, Any]], blobs: Path,
                 bundles: dict[tuple[str, str], Bundle], tiers: Iterable[str],
                 classifiers: Sequence[str]) -> dict[str, Any]:
    """The Classification of one Run (Req 3.1, 3.2, 4.3, 5.3, 5.4); raises ModelUnavailable first."""
    tiers = _canonical(tiers)
    name = tier_set_name(tiers)
    chosen = []
    for clf in classifiers:
        b = bundles.get((clf, name))
        if b is None:
            raise ModelUnavailable(model_id(clf, tiers, FEATURE_SET_VERSION))
        chosen.append((clf, b))
    row = run_features(ctrl, stages, blobs)
    predictions = []
    for clf, b in chosen:
        # plain row_vector: the all-missing column rule is fit-time only; the fitted imputer covers NaN
        p = float(b.model.predict_proba([row_vector(row, b.manifest["feature_columns"], clf)])[0, 1])
        predictions.append({"classifier": clf, "model_id": b.manifest["model_id"],
                            "prediction": "genuine" if p >= 0.5 else "impostor", "p_genuine": p,
                            "cv_auc": b.manifest.get("cv_auc")})
    return {"task_id": ctrl.get("task_id"), "run_t_wall": row.get("t_wall"), "tiers": tiers,
            "feature_set_version": FEATURE_SET_VERSION, "predictions": predictions}


REPORT_CONDITIONS = ("R0", "R1", "R2")
def _fmt(x: Any) -> str:
    return "n/a" if x is None else f"{x:.3f}"
def render_report(manifests: Sequence[dict[str, Any]]) -> str:
    """Markdown AUC table of the saved Model_Bundles (CV, holdout, holdout per condition, control-mode shift)."""
    ms = sorted(manifests, key=lambda m: (m["classifier"], TIER_SETS.index(tuple(m["tier_set"]))))
    versions = sorted({m["pipeline_version"] for m in ms})
    seeds = sorted({m["seed"] for m in ms})
    lines = [f"# Observer model AUCs ({FEATURE_SET_VERSION})", "",
             f"Written by `python -m fpv.observer report` from {len(ms)} `manifest.json` files. "
             f"Models trained at pipeline_version {', '.join(versions)}, seed {', '.join(map(str, seeds))}, "
             f"on {ms[0]['composition']['rows']} pool rows from {ms[0]['composition']['n_subjects']} subjects.", "",
             "CV AUC: subject-grouped stratified 5-fold CV on the whole pool. Holdout AUC: fit on the train split, "
             "scored on the validation split. Per-condition columns: validation rows with control_mode "
             "`controller` and presentation_group `1`. Flip fraction: `control_mode_shift` (t1 tier sets only).", "",
             "| Model_ID | CV AUC | Holdout AUC | " + " | ".join(f"Holdout {c}" for c in REPORT_CONDITIONS)
             + " | Flip fraction |",
             "|---|---|---|" + "---|" * len(REPORT_CONDITIONS) + "---|"]
    for m in ms:
        by_cond = {g["condition"]: g["auc"] for g in m["holdout_auc"]["groups"]
                   if g["control_mode"] == "controller" and g["presentation_group"] == "1"}
        shift = m.get("control_mode_shift")
        lines.append(f"| `{m['model_id']}` | {_fmt(m['cv_auc'])} | {_fmt(m['holdout_auc']['auc'])} | "
                     + " | ".join(_fmt(by_cond.get(c)) for c in REPORT_CONDITIONS)
                     + (f" | {shift['flip_fraction']:.4f} |" if shift else " | - |"))
    return "\n".join(lines) + "\n\n![CV and holdout AUC per tier set](auc.png)\n"
def plot_report(manifests: Sequence[dict[str, Any]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [tier_set_name(t) for t in TIER_SETS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (title, get) in zip(axes, (("CV AUC", lambda m: m["cv_auc"]),
                                       ("Holdout AUC", lambda m: m["holdout_auc"]["auc"]))):
        for k, clf in enumerate(CLASSIFIERS):
            auc = {m["tier_set_name"]: get(m) for m in manifests if m["classifier"] == clf}
            ax.bar([i + (k - 0.5) * 0.4 for i in range(len(names))],
                   [auc.get(n) or 0.0 for n in names], width=0.4, label=clf)
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(names)), names, rotation=30)
        ax.set_title(title)
        ax.set_ylim(0, 1.1)  # headroom for the legend above the ~0.89 bars
    axes[0].set_ylabel("ROC AUC (genuine vs impostor)")
    axes[0].legend(loc="upper center", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
def report(models: Path, out: Path) -> int:
    manifests = [json.loads(p.read_text(encoding="utf-8"))
                 for p in sorted((models / FEATURE_SET_VERSION).glob("*/*/manifest.json"))]
    if not manifests:
        print(f"error: no manifest.json under {models / FEATURE_SET_VERSION}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(render_report(manifests), encoding="utf-8")
    plot_report(manifests, out / "auc.png")
    print(f"wrote {out / 'report.md'} and {out / 'auc.png'} from {len(manifests)} manifests")
    return 0
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fpv.observer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="pool Training_Inputs and fit one Model_Bundle per Classifier and Tier_Set")
    t.add_argument("--input", nargs=2, action="append", metavar=("CONDITION", "CSV"),
                   help=f"Training_Input; default: the lines of {INPUTS_FILE}")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", type=Path, default=Path("data/models/observer"))
    r = sub.add_parser("report", help="AUC table and plot from the saved Model_Bundle manifests")
    r.add_argument("--models", type=Path, default=Path("data/models/observer"))
    r.add_argument("--out", type=Path, default=Path("data/quality_reports/observer"))
    args = ap.parse_args(argv)
    if args.cmd == "report":
        return report(args.models, args.out)
    try:
        pairs = [(c, Path(p)) for c, p in args.input] if args.input else read_inputs_file()
        pool = train([read_input(c, p) for c, p in pairs], args.seed, args.out)
    except TrainError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"trained on {len(pool)} pool rows from {len(pairs)} inputs into {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
