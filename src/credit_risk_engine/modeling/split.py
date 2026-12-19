from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold, train_test_split

from credit_risk_engine.config import ID, PROCESSED_DIR, SEED, TARGET
from credit_risk_engine.modeling.data import HOLDOUT, SPLIT_PATH
from credit_risk_engine.utils import log, setup_logging, stage

HOLDOUT_FRAC = 0.2
N_FOLDS = 5


def make_split(y: np.ndarray, seed: int = SEED) -> np.ndarray:
    idx = np.arange(len(y))
    dev, hold = train_test_split(idx, test_size=HOLDOUT_FRAC, stratify=y, random_state=seed)
    fold = np.full(len(y), HOLDOUT, dtype=np.int8)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(skf.split(dev, y[dev])):
        fold[dev[va]] = k
    return fold


def main() -> None:
    setup_logging()
    with stage("split"):
        df = pl.read_parquet(PROCESSED_DIR / "train.parquet", columns=[ID, TARGET])
        if df[ID].n_unique() != df.height:
            raise RuntimeError("duplicate SK_ID_CURR in train: split would leak applicants")
        fold = make_split(df[TARGET].to_numpy())
        out = df.select(ID).with_columns(pl.Series("fold", fold))
        SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(SPLIT_PATH)
        summary = (
            df.with_columns(pl.Series("fold", fold))
            .group_by("fold")
            .agg(pl.len().alias("rows"), pl.col(TARGET).mean().alias("default_rate"))
            .sort("fold")
        )
        for row in summary.iter_rows(named=True):
            name = "holdout" if row["fold"] == HOLDOUT else f"fold {row['fold']}"
            log.info("%-8s %7d rows  default rate %.4f", name, row["rows"], row["default_rate"])


if __name__ == "__main__":
    main()
