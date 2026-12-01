"""Observer_CLI: `python -m fpv.agents.observer classify TASK_ID --tiers t1 [t2 ...]` (Req 8).

Sends one Classify_Request to the Observer_Agent and prints its Predictions. Arguments are
validated locally first with the validators the Observer_Agent uses, so a bad argument sends
nothing. a2a/httpx are imported only on the send path. The CLI takes no decision, score,
threshold or label, reads no data files and never talks to the Controller_Agent (Req 8.9, 8.10).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Any

from fpv.observer import validate_classifiers, validate_tiers

DEFAULT_URL = "http://observer:8080/"
TIMEOUT_S = 30.0
INVALID_INPUT = "invalid_input"  # == codec.ErrorCode values; codec is imported lazily (it pulls numpy)
OBSERVER_UNAVAILABLE = "observer_unavailable"


class ObserverUnavailable(Exception):
    """No answer from the Observer_Agent within the timeout, or it was unreachable (Req 8.8)."""


def classify(url: str, request: dict[str, Any], timeout_s: float = TIMEOUT_S) -> tuple[str, dict[str, Any]]:
    """Send one Classify_Request: `(task state, artifact or status data)`."""
    import httpx
    from a2a.client import A2AClientError

    from fpv.agents.client import A2AClient, result_payload
    from fpv.agents.codec import Payload, RemoteStageError

    async def go() -> Any:
        c = A2AClient(url, "observer", agent="observer_cli", timeout_s=timeout_s)
        try:
            return await asyncio.wait_for(c.call(Payload(data=request), {"skill": "classify_attempt"}), timeout_s)
        finally:
            await c.aclose()

    try:
        task = asyncio.run(go())
    except (TimeoutError, httpx.HTTPError, A2AClientError, RemoteStageError, OSError) as exc:
        raise ObserverUnavailable(f"{type(exc).__name__}: {exc}") from exc
    state, p = result_payload(task)
    return state, p.data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fpv.agents.observer")
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("classify", help="classify one Controller_Agent verify task")
    c.add_argument("task_id")
    c.add_argument("--tiers", nargs="*", default=[])
    c.add_argument("--classifiers", nargs="*", default=["gradient_boosting"])
    args = ap.parse_args(argv)

    err = validate_tiers(args.tiers) or validate_classifiers(args.classifiers)
    if err:
        print(f"{INVALID_INPUT}: {err}", file=sys.stderr)
        return 2
    request = {"task_id": args.task_id, "tiers": [t.lower() for t in args.tiers], "classifiers": args.classifiers}

    try:
        state, data = classify(os.environ.get("FPV_OBSERVER_URL") or DEFAULT_URL, request)
    except ObserverUnavailable as exc:
        print(f"{OBSERVER_UNAVAILABLE}: {exc}", file=sys.stderr)
        return 1
    if state != "TASK_STATE_COMPLETED":
        print(f"{data.get('error_code', state)}: {data.get('error', '')}", file=sys.stderr)
        return 1
    for p in data.get("predictions", []):
        print(f"{p['classifier']}\t{p['prediction']}\tp_genuine={p['p_genuine']:.3f}\t"
              f"model_id={p['model_id']}\tcv_auc={p['cv_auc']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
