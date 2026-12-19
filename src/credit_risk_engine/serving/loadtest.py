from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime

import httpx
import numpy as np

from credit_risk_engine.config import REPORTS_DIR
from credit_risk_engine.utils import log, setup_logging, write_json


def pct(values: list[float]) -> dict[str, float]:
    a = np.asarray(values)
    return {
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "mean": float(a.mean()),
        "max": float(a.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Latency benchmark for POST /predict.")
    parser.add_argument("--url", default="http://localhost:7860")
    parser.add_argument("--label", default="local", help="e.g. local, live")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--explain", action="store_true", help="request SHAP reasons too")
    args = parser.parse_args()
    setup_logging()
    url = args.url.rstrip("/")

    with httpx.Client(timeout=httpx.Timeout(180.0)) as client:
        payload = client.get(f"{url}/example").raise_for_status().json()
        payload["explain"] = args.explain
        for _ in range(args.warmup):
            client.post(f"{url}/predict", json=payload).raise_for_status()
        e2e, server = [], []
        for _ in range(args.n):
            t0 = time.perf_counter()
            r = client.post(f"{url}/predict", json=payload)
            e2e.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            server.append(float(r.headers["x-process-time-ms"]))

    result = {
        "url": url,
        "label": args.label,
        "requests": args.n,
        "explain": args.explain,
        "features_sent": len(payload["features"]),
        "end_to_end_ms": pct(e2e),
        "server_ms": pct(server),
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    suffix = "_explain" if args.explain else ""
    write_json(REPORTS_DIR / f"latency_{args.label}{suffix}.json", result)
    log.info(
        "%s: server p50 %.2f / p95 %.2f ms | end-to-end p50 %.1f / p95 %.1f ms",
        args.label,
        result["server_ms"]["p50"],
        result["server_ms"]["p95"],
        result["end_to_end_ms"]["p50"],
        result["end_to_end_ms"]["p95"],
    )


if __name__ == "__main__":
    main()
