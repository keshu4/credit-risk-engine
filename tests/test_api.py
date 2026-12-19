import json

import lightgbm as lgb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from credit_risk_engine.calibration import IsotonicCalibrator
from credit_risk_engine.serving import app as app_module

FEATURES = ["EXT_SOURCE_2", "EXT_SOURCE_MEAN", "AMT_CREDIT", "CREDIT_TO_INCOME", "CODE_GENDER"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("bundle")
    rng = np.random.default_rng(0)
    X = rng.random((2000, len(FEATURES)))
    y = (rng.random(2000) < 0.3 * (1 - X[:, 0])).astype(int)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 7},
        lgb.Dataset(X, y, feature_name=FEATURES),
        num_boost_round=20,
    )
    booster.save_model(str(d / "model.txt"))
    IsotonicCalibrator.fit(booster.predict(X), y).save(d / "calibrator.json")
    (d / "features.json").write_text(
        json.dumps({"features": FEATURES, "categorical": {"CODE_GENDER": ["F", "M", "XNA"]}})
    )
    (d / "example.json").write_text(json.dumps({f: 0.5 for f in FEATURES} | {"CODE_GENDER": "F"}))
    (d / "meta.json").write_text(json.dumps({"cutoff": 0.15, "version": "test", "holdout": {}}))
    app_module.MODEL_DIR = d
    with TestClient(app_module.app) as c:
        yield c


def test_health_and_pages(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "Credit Risk Engine" in client.get("/").text
    assert set(client.get("/example").json()["features"]) == set(FEATURES)


def test_predict_derives_features_and_explains(client):
    r = client.post(
        "/predict",
        json={
            "features": {
                "EXT_SOURCE_2": 0.9,
                "AMT_CREDIT": 1e5,
                "AMT_INCOME_TOTAL": 5e4,
                "CODE_GENDER": "M",
                "NOT_A_FEATURE": 1,
            },
            "explain": True,
            "top_k": 3,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["probability_of_default"] <= 1
    assert body["decision"] in {"approve", "decline"}
    assert body["unknown_features"] == ["NOT_A_FEATURE"]
    assert body["features_provided"] == 5
    assert len(body["top_factors"]) == 3
    assert float(r.headers["x-process-time-ms"]) > 0


def test_predict_rejects_wrong_types(client):
    assert client.post("/predict", json={"features": {"CODE_GENDER": 1}}).status_code == 422
    assert client.post("/predict", json={"features": {"AMT_CREDIT": "lots"}}).status_code == 422
    r = client.post("/predict", json={"features": {"CODE_GENDER": "Q"}})
    assert r.json()["unknown_categories"] == {"CODE_GENDER": "Q"}
