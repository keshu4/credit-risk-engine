from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from synthetic import write_synthetic

STAGES = [
    ["credit_risk_engine.data.convert"],
    ["credit_risk_engine.features.build"],
    ["credit_risk_engine.modeling.split"],
    ["credit_risk_engine.modeling.train", "--model", "lgbm", "--fast"],
    ["credit_risk_engine.modeling.train", "--model", "xgb", "--fast"],
    ["credit_risk_engine.modeling.evaluate", "--model", "lgbm"],
    ["credit_risk_engine.modeling.evaluate", "--model", "xgb"],
    ["credit_risk_engine.modeling.profit", "--model", "lgbm"],
    ["credit_risk_engine.modeling.explain", "--sample", "500"],
    ["credit_risk_engine.modeling.submit"],
    ["credit_risk_engine.serving.export"],
    ["credit_risk_engine.report", "--no-readme"],
]


def main() -> None:
    root = Path(tempfile.mkdtemp(prefix="cre-smoke-"))
    env = os.environ | {"CRE_ROOT": str(root)}
    t0 = time.perf_counter()
    write_synthetic(root / "data" / "raw")
    for args in STAGES:
        print(f"--> {' '.join(args)}", flush=True)
        res = subprocess.run([sys.executable, "-m", *args], env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-3000:], res.stderr[-3000:], sep="\n")
            sys.exit(f"SMOKE FAILED at {' '.join(args)} (outputs in {root})")

    check = (
        "from credit_risk_engine.config import MODELS_DIR, BUNDLE_NAME\n"
        "from credit_risk_engine.serving.model import Scorer\n"
        "s = Scorer(MODELS_DIR / BUNDLE_NAME)\n"
        "r = s.score(s.example, explain=True)\n"
        "assert 0 <= r['probability_of_default'] <= 1 and r['top_factors'], r\n"
        "print('scored example applicant: PD=%.4f decision=%s' % "
        "(r['probability_of_default'], r['decision']))\n"
    )
    res = subprocess.run([sys.executable, "-c", check], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"SMOKE FAILED scoring the bundle:\n{res.stderr[-3000:]}")
    print(res.stdout.strip())
    print(f"SMOKE OK in {time.perf_counter() - t0:.0f}s (artifacts in {root})")


if __name__ == "__main__":
    main()
