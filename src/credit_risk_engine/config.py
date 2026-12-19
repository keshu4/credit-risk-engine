from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("CRE_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

COMPETITION = "home-credit-default-risk"
TARGET = "TARGET"
ID = "SK_ID_CURR"
SEED = 42
BUNDLE_NAME = "credit-risk-lgbm"

MARGIN = 0.12
LGD = 0.60


@dataclass(frozen=True, slots=True)
class TableSpec:
    filename: str
    rows: int
    cols: int


TABLES: dict[str, TableSpec] = {
    "application_train": TableSpec("application_train.csv", 307_511, 122),
    "application_test": TableSpec("application_test.csv", 48_744, 121),
    "bureau": TableSpec("bureau.csv", 1_716_428, 17),
    "bureau_balance": TableSpec("bureau_balance.csv", 27_299_925, 3),
    "previous_application": TableSpec("previous_application.csv", 1_670_214, 37),
    "pos_cash_balance": TableSpec("POS_CASH_balance.csv", 10_001_358, 8),
    "installments_payments": TableSpec("installments_payments.csv", 13_605_401, 8),
    "credit_card_balance": TableSpec("credit_card_balance.csv", 3_840_312, 23),
}
