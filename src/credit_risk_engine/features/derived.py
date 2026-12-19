from __future__ import annotations

import math
import statistics
from typing import Any

DAYS_ANOMALY = 365243
EXT = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
RATIOS = {
    "CREDIT_TO_INCOME": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
    "ANNUITY_TO_INCOME": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
    "ANNUITY_TO_CREDIT": ("AMT_ANNUITY", "AMT_CREDIT"),
    "CREDIT_TO_GOODS": ("AMT_CREDIT", "AMT_GOODS_PRICE"),
    "EMPLOYED_TO_AGE": ("DAYS_EMPLOYED", "DAYS_BIRTH"),
    "INCOME_PER_PERSON": ("AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"),
}
INPUTS = {c for pair in RATIOS.values() for c in pair} | set(EXT)
DERIVED = (
    *RATIOS,
    "DAYS_EMPLOYED_ANOM",
    "EXT_SOURCE_MEAN",
    "EXT_SOURCE_MIN",
    "EXT_SOURCE_MAX",
    "EXT_SOURCE_STD",
    "EXT_SOURCE_PROD",
    "EXT_SOURCE_NULLS",
)


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, str | bool):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def derive_application(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    days_emp = _num(out.get("DAYS_EMPLOYED"))
    if days_emp == DAYS_ANOMALY:
        out["DAYS_EMPLOYED"], days_emp = None, None
        out.setdefault("DAYS_EMPLOYED_ANOM", 1)
    elif days_emp is not None:
        out.setdefault("DAYS_EMPLOYED_ANOM", 0)

    def set_if_absent(name: str, value: float | None) -> None:
        if out.get(name) is None:
            out[name] = value

    for name, (a, b) in RATIOS.items():
        num = days_emp if a == "DAYS_EMPLOYED" else _num(out.get(a))
        den = _num(out.get(b))
        set_if_absent(name, num / den if num is not None and den not in (None, 0.0) else None)

    ext = [_num(out.get(c)) for c in EXT]
    present = [v for v in ext if v is not None]
    set_if_absent("EXT_SOURCE_MEAN", statistics.fmean(present) if present else None)
    set_if_absent("EXT_SOURCE_MIN", min(present) if present else None)
    set_if_absent("EXT_SOURCE_MAX", max(present) if present else None)
    set_if_absent("EXT_SOURCE_STD", statistics.stdev(present) if len(present) > 1 else None)
    set_if_absent("EXT_SOURCE_PROD", math.prod(ext) if len(present) == 3 else None)
    set_if_absent("EXT_SOURCE_NULLS", float(3 - len(present)))
    return out
