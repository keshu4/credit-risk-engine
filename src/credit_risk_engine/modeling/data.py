from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from credit_risk_engine.config import ARTIFACTS_DIR, ID, PROCESSED_DIR, TARGET
from credit_risk_engine.utils import read_json

SPLIT_PATH = ARTIFACTS_DIR / "split.parquet"
HOLDOUT = -1


@dataclass
class TrainData:
    ids: np.ndarray
    X: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    features: list[str]

    @property
    def dev(self) -> np.ndarray:
        return np.flatnonzero(self.fold != HOLDOUT)

    @property
    def holdout(self) -> np.ndarray:
        return np.flatnonzero(self.fold == HOLDOUT)


def feature_names() -> list[str]:
    return read_json(PROCESSED_DIR / "feature_meta.json")["features"]


def load_train() -> TrainData:
    features = feature_names()
    df = pl.read_parquet(PROCESSED_DIR / "train.parquet")
    split = pl.read_parquet(SPLIT_PATH)
    df = df.join(split, on=ID, how="inner")
    if df.height != split.height:
        raise RuntimeError("split.parquet does not match train.parquet; re-run the split stage")
    return TrainData(
        ids=df[ID].to_numpy(),
        X=df.select(features).to_numpy().astype(np.float32, copy=False),
        y=df[TARGET].to_numpy().astype(np.int8),
        fold=df["fold"].to_numpy(),
        features=features,
    )


def load_test() -> tuple[np.ndarray, np.ndarray]:
    features = feature_names()
    df = pl.read_parquet(PROCESSED_DIR / "test.parquet")
    return df[ID].to_numpy(), df.select(features).to_numpy().astype(np.float32, copy=False)
