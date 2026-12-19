from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from credit_risk_engine.config import BUNDLE_NAME, MODELS_DIR
from credit_risk_engine.serving.model import Scorer

MODEL_DIR = Path(os.environ.get("CRE_MODEL_DIR", MODELS_DIR / BUNDLE_NAME))


class PredictRequest(BaseModel):
    features: dict[str, float | int | str | None] = Field(
        ...,
        description="Feature values by name. Anything left out is treated as missing. "
        "GET /example returns a full example.",
        examples=[
            {
                "EXT_SOURCE_2": 0.62,
                "EXT_SOURCE_3": 0.51,
                "AMT_CREDIT": 450000,
                "AMT_ANNUITY": 24000,
                "DAYS_BIRTH": -14000,
                "CODE_GENDER": "F",
            }
        ],
    )
    explain: bool = Field(False, description="Also return the main reasons for the score.")
    top_k: int = Field(5, ge=1, le=20, description="Number of reasons to return.")


class Factor(BaseModel):
    feature: str
    value: float | str | None
    contribution: float = Field(description="SHAP value. Positive means higher risk.")
    effect: Literal["raises risk", "lowers risk"]


class PredictResponse(BaseModel):
    probability_of_default: float = Field(description="Chance that the applicant defaults.")
    raw_score: float = Field(description="Model output before calibration.")
    decision: Literal["approve", "decline"]
    cutoff: float = Field(description="Applicants at or above this probability are declined.")
    model_version: str
    features_provided: int
    features_missing: int
    unknown_features: list[str]
    unknown_categories: dict[str, str]
    top_factors: list[Factor] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.scorer = Scorer(MODEL_DIR)
    yield


app = FastAPI(
    title="Credit Risk Engine",
    version="1.0.0",
    description="Estimates how likely a loan applicant is to default and whether to approve "
    "the loan.",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.3f}"
    return response


@app.get("/health")
async def health(request: Request) -> dict:
    s: Scorer = request.app.state.scorer
    return {"status": "ok", "model_version": s.version, "n_features": len(s.features)}


@app.get("/model")
async def model_info(request: Request) -> dict:
    return request.app.state.scorer.meta


@app.get("/example")
async def example(request: Request) -> dict:
    return {"features": request.app.state.scorer.example, "explain": True}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest, request: Request) -> dict:
    try:
        return request.app.state.scorer.score(req.features, req.explain, req.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> str:
    m = request.app.state.scorer.meta
    h, k = m.get("holdout", {}), m.get("kaggle") or {}
    rows = [
        ("AUC on held-out applicants", f"{h.get('auc', 0):.4f}"),
        ("Gini", f"{h.get('gini', 0):.4f}"),
        ("KS", f"{h.get('ks', 0):.4f}"),
        ("Approval threshold (probability of default)", f"{m.get('cutoff', 0):.3f}"),
    ]
    if k.get("private_auc"):
        rows.insert(0, ("Kaggle private leaderboard AUC", f"{k['private_auc']:.5f}"))
    table = "".join(f"<tr><td>{escape(a)}</td><td><b>{escape(b)}</b></td></tr>" for a, b in rows)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Credit Risk Engine</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 20px;color:#191919}}
table{{border-collapse:collapse;width:100%;margin:16px 0}} td{{padding:6px 8px;border-bottom:1px solid #e6e6e6}}
code,pre{{background:#f4f4f4;border-radius:4px;padding:2px 6px;font-size:14px}} pre{{padding:12px;overflow-x:auto}}
a{{color:#1b64be}} .muted{{color:#666}}</style></head><body>
<h1>Credit Risk Engine</h1>
<p>This service estimates how likely a loan applicant is to miss repayments and says
whether to approve the loan. The model was trained on 307,511 past loan applications from
Home Credit. The approval threshold is set where the lender makes the most money, because
approving someone who defaults costs far more than turning away someone who would have
repaid. Each answer can include the main reasons behind it.</p>
<table>{table}</table>
<p><a href="/docs">API docs</a> | <a href="/example">Example input</a> |
<a href="/model">Model details</a> | <a href="/health">Health</a></p>
<pre>curl -s -X POST {escape(str(request.base_url))}predict -H 'Content-Type: application/json' \\
  -d '{{"features": {{"EXT_SOURCE_2": 0.62, "EXT_SOURCE_3": 0.51, "AMT_CREDIT": 450000}}, "explain": true}}'</pre>
<p class="muted">Model version {escape(str(m.get("version")))}, {m.get("n_features")}
features. Features you leave out are treated as missing.</p></body></html>"""
