from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


def _pick(rng: np.random.Generator, values: list[str], n: int, null_frac: float = 0.0):
    out = rng.choice(np.array(values, dtype=object), size=n)
    if null_frac:
        out[rng.random(n) < null_frac] = None
    return out.tolist()


def _application(rng, ids: np.ndarray, z: np.ndarray, with_target: bool) -> pl.DataFrame:
    n = len(ids)
    income = rng.lognormal(11.9, 0.5, n).round(1)
    credit = (income * rng.uniform(1, 5, n)).round(1)
    pensioner = rng.random(n) < 0.18

    def ext(s):
        return np.clip(0.5 - 0.15 * z + rng.normal(0, s, n), 0.01, 0.99)

    e1, e2, e3 = ext(0.2), ext(0.12), ext(0.15)
    e1[rng.random(n) < 0.55] = np.nan
    e3[rng.random(n) < 0.2] = np.nan
    data = {
        "SK_ID_CURR": ids,
        "NAME_CONTRACT_TYPE": _pick(rng, ["Cash loans", "Revolving loans"], n),
        "CODE_GENDER": _pick(rng, ["F", "M", "XNA"], n),
        "FLAG_OWN_CAR": _pick(rng, ["Y", "N"], n),
        "FLAG_OWN_REALTY": _pick(rng, ["Y", "N"], n),
        "CNT_CHILDREN": rng.poisson(0.4, n),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": (credit / rng.uniform(10, 40, n)).round(1),
        "AMT_GOODS_PRICE": (credit * rng.uniform(0.8, 1.0, n)).round(1),
        "NAME_TYPE_SUITE": _pick(rng, ["Unaccompanied", "Family", "Spouse, partner"], n, 0.05),
        "NAME_INCOME_TYPE": np.where(
            pensioner, "Pensioner", np.array(_pick(rng, ["Working", "Commercial associate"], n))
        ),
        "NAME_EDUCATION_TYPE": _pick(rng, ["Secondary / secondary special", "Higher education"], n),
        "NAME_FAMILY_STATUS": _pick(rng, ["Married", "Single / not married", "Widow"], n),
        "REGION_POPULATION_RELATIVE": rng.uniform(0.001, 0.07, n).round(6),
        "DAYS_BIRTH": -rng.integers(7500, 25000, n),
        "DAYS_EMPLOYED": np.where(pensioner, 365243, -rng.integers(0, 15000, n)),
        "DAYS_REGISTRATION": -rng.uniform(0, 20000, n).round(1),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "OWN_CAR_AGE": np.where(rng.random(n) < 0.65, np.nan, rng.integers(0, 30, n)),
        "OCCUPATION_TYPE": _pick(rng, ["Laborers", "Core staff", "Drivers", "Managers"], n, 0.3),
        "CNT_FAM_MEMBERS": rng.integers(1, 5, n).astype(float),
        "REGION_RATING_CLIENT": rng.integers(1, 4, n),
        "ORGANIZATION_TYPE": _pick(rng, ["Business Entity Type 3", "XNA", "Self-employed"], n),
        "EXT_SOURCE_1": e1,
        "EXT_SOURCE_2": e2,
        "EXT_SOURCE_3": e3,
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 4000, n).astype(float),
        "FLAG_DOCUMENT_3": rng.integers(0, 2, n),
        "AMT_REQ_CREDIT_BUREAU_YEAR": rng.poisson(1.5, n).astype(float),
    }
    if with_target:
        p = 1 / (1 + np.exp(-(-2.7 + 1.1 * z)))
        data = {"SK_ID_CURR": ids, "TARGET": (rng.random(n) < p).astype(int), **data}
    return pl.DataFrame(data, strict=False)


def write_synthetic(raw_dir: Path, n_train: int = 3000, n_test: int = 600, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    n = n_train + n_test
    ids = np.arange(100_002, 100_002 + n)
    z = rng.normal(size=n)
    zmap = dict(zip(ids, z, strict=True))

    _application(rng, ids[:n_train], z[:n_train], True).write_csv(raw_dir / "application_train.csv")
    _application(rng, ids[n_train:], z[n_train:], False).write_csv(raw_dir / "application_test.csv")

    cur = np.repeat(ids, rng.poisson(4, n))
    m = len(cur)
    zc = np.array([zmap[i] for i in cur])
    bureau = pl.DataFrame(
        {
            "SK_ID_CURR": cur,
            "SK_ID_BUREAU": np.arange(5_000_000, 5_000_000 + m),
            "CREDIT_ACTIVE": _pick(rng, ["Active", "Closed", "Sold"], m),
            "CREDIT_CURRENCY": _pick(rng, ["currency 1", "currency 2"], m),
            "DAYS_CREDIT": -rng.integers(0, 2900, m),
            "CREDIT_DAY_OVERDUE": np.where(
                rng.random(m) < 0.03 + 0.03 * (zc > 1), rng.integers(1, 90, m), 0
            ),
            "DAYS_CREDIT_ENDDATE": rng.normal(500, 1000, m).round(1),
            "DAYS_ENDDATE_FACT": np.where(
                rng.random(m) < 0.4, np.nan, -rng.uniform(0, 2900, m).round(1)
            ),
            "AMT_CREDIT_MAX_OVERDUE": np.where(
                rng.random(m) < 0.6, np.nan, rng.exponential(2000, m).round(1)
            ),
            "CNT_CREDIT_PROLONG": rng.poisson(0.01, m),
            "AMT_CREDIT_SUM": rng.lognormal(12, 1, m).round(1),
            "AMT_CREDIT_SUM_DEBT": rng.lognormal(10, 2, m).round(1) * (1 + 0.5 * (zc > 0)),
            "AMT_CREDIT_SUM_LIMIT": np.where(rng.random(m) < 0.4, np.nan, 0.0),
            "AMT_CREDIT_SUM_OVERDUE": np.where(
                rng.random(m) < 0.02, rng.exponential(500, m), 0.0
            ).round(1),
            "CREDIT_TYPE": _pick(rng, ["Consumer credit", "Credit card", "Car loan"], m),
            "DAYS_CREDIT_UPDATE": -rng.integers(0, 2900, m),
            "AMT_ANNUITY": np.where(rng.random(m) < 0.7, np.nan, rng.lognormal(9, 1, m).round(1)),
        },
        strict=False,
    )
    bureau.write_csv(raw_dir / "bureau.csv")

    bid = np.repeat(bureau["SK_ID_BUREAU"].to_numpy(), rng.integers(1, 12, m))
    k = len(bid)
    pl.DataFrame(
        {
            "SK_ID_BUREAU": bid,
            "MONTHS_BALANCE": -rng.integers(0, 96, k),
            "STATUS": _pick(rng, ["0", "0", "0", "C", "X", "1", "2", "5"], k),
        },
        strict=False,
    ).write_csv(raw_dir / "bureau_balance.csv")

    pcur = np.repeat(ids, rng.poisson(5, n))
    q = len(pcur)
    zp = np.array([zmap[i] for i in pcur])
    prev_ids = np.arange(1_000_000, 1_000_000 + q)

    def anom():
        return np.where(rng.random(q) < 0.3, 365243.0, -rng.uniform(0, 2900, q).round(1))

    status = np.where(
        rng.random(q) < 0.15 + 0.1 * (zp > 1),
        "Refused",
        np.array(_pick(rng, ["Approved", "Canceled"], q)),
    )
    pl.DataFrame(
        {
            "SK_ID_PREV": prev_ids,
            "SK_ID_CURR": pcur,
            "NAME_CONTRACT_TYPE": _pick(
                rng, ["Consumer loans", "Cash loans", "Revolving loans"], q
            ),
            "AMT_ANNUITY": rng.lognormal(9, 0.8, q).round(1),
            "AMT_APPLICATION": rng.lognormal(11.5, 1, q).round(1),
            "AMT_CREDIT": rng.lognormal(11.5, 1, q).round(1),
            "AMT_DOWN_PAYMENT": np.where(
                rng.random(q) < 0.5, np.nan, rng.exponential(3000, q).round(1)
            ),
            "AMT_GOODS_PRICE": rng.lognormal(11.4, 1, q).round(1),
            "WEEKDAY_APPR_PROCESS_START": _pick(rng, ["MONDAY", "FRIDAY", "SUNDAY"], q),
            "HOUR_APPR_PROCESS_START": rng.integers(0, 24, q),
            "FLAG_LAST_APPL_PER_CONTRACT": _pick(rng, ["Y", "N"], q),
            "NFLAG_LAST_APPL_IN_DAY": rng.integers(0, 2, q),
            "RATE_DOWN_PAYMENT": np.where(rng.random(q) < 0.5, np.nan, rng.uniform(0, 0.3, q)),
            "RATE_INTEREST_PRIMARY": np.where(
                rng.random(q) < 0.99, np.nan, rng.uniform(0.03, 0.2, q)
            ),
            "RATE_INTEREST_PRIVILEGED": np.where(
                rng.random(q) < 0.99, np.nan, rng.uniform(0.3, 1, q)
            ),
            "NAME_CASH_LOAN_PURPOSE": _pick(rng, ["XAP", "XNA", "Repairs"], q),
            "NAME_CONTRACT_STATUS": status,
            "DAYS_DECISION": -rng.integers(1, 2900, q),
            "NAME_PAYMENT_TYPE": _pick(rng, ["Cash through the bank", "XNA"], q),
            "CODE_REJECT_REASON": _pick(rng, ["XAP", "HC", "LIMIT"], q),
            "NAME_TYPE_SUITE": _pick(rng, ["Unaccompanied", "Family", "Spouse, partner"], q, 0.5),
            "NAME_CLIENT_TYPE": _pick(rng, ["Repeater", "New", "Refreshed"], q),
            "NAME_GOODS_CATEGORY": _pick(rng, ["XNA", "Mobile", "Consumer Electronics"], q),
            "NAME_PORTFOLIO": _pick(rng, ["POS", "Cash", "XNA", "Cards"], q),
            "NAME_PRODUCT_TYPE": _pick(rng, ["XNA", "x-sell", "walk-in"], q),
            "CHANNEL_TYPE": _pick(rng, ["Credit and cash offices", "Country-wide", "Stone"], q),
            "SELLERPLACE_AREA": rng.integers(-1, 500, q),
            "NAME_SELLER_INDUSTRY": _pick(rng, ["XNA", "Consumer electronics", "Connectivity"], q),
            "CNT_PAYMENT": rng.choice([6.0, 12.0, 24.0, np.nan], q),
            "NAME_YIELD_GROUP": _pick(rng, ["XNA", "middle", "high", "low_normal"], q),
            "PRODUCT_COMBINATION": _pick(
                rng, ["Cash", "POS mobile with interest", "Card Street"], q, 0.01
            ),
            "DAYS_FIRST_DRAWING": anom(),
            "DAYS_FIRST_DUE": anom(),
            "DAYS_LAST_DUE_1ST_VERSION": anom(),
            "DAYS_LAST_DUE": anom(),
            "DAYS_TERMINATION": anom(),
            "NFLAG_INSURED_ON_APPROVAL": np.where(
                rng.random(q) < 0.4, np.nan, rng.integers(0, 2, q)
            ),
        },
        strict=False,
    ).write_csv(raw_dir / "previous_application.csv")

    reps = rng.integers(1, 10, q)
    r_prev, r_cur = np.repeat(prev_ids, reps), np.repeat(pcur, reps)
    r_z = np.repeat(zp, reps)
    r = len(r_prev)
    late = rng.random(r) < 0.05 + 0.08 * (r_z > 1)
    pl.DataFrame(
        {
            "SK_ID_PREV": r_prev,
            "SK_ID_CURR": r_cur,
            "MONTHS_BALANCE": -rng.integers(1, 96, r),
            "CNT_INSTALMENT": rng.choice([6.0, 12.0, 24.0], r),
            "CNT_INSTALMENT_FUTURE": rng.integers(0, 24, r).astype(float),
            "NAME_CONTRACT_STATUS": _pick(rng, ["Active", "Completed", "Signed"], r),
            "SK_DPD": np.where(late, rng.integers(1, 60, r), 0),
            "SK_DPD_DEF": np.where(late, rng.integers(0, 30, r), 0),
        },
        strict=False,
    ).write_csv(raw_dir / "POS_CASH_balance.csv")

    due = -rng.integers(1, 2900, r).astype(float)
    inst = rng.lognormal(9, 0.8, r).round(1)
    pl.DataFrame(
        {
            "SK_ID_PREV": r_prev,
            "SK_ID_CURR": r_cur,
            "NUM_INSTALMENT_VERSION": rng.integers(0, 3, r).astype(float),
            "NUM_INSTALMENT_NUMBER": rng.integers(1, 24, r),
            "DAYS_INSTALMENT": due,
            "DAYS_ENTRY_PAYMENT": np.where(
                late, due + rng.integers(1, 40, r), due - rng.integers(0, 10, r)
            ),
            "AMT_INSTALMENT": inst,
            "AMT_PAYMENT": np.where(late & (rng.random(r) < 0.5), inst * 0.5, inst).round(1),
        }
    ).write_csv(raw_dir / "installments_payments.csv")

    cc = rng.random(q) < 0.25
    c_prev, c_cur = np.repeat(prev_ids[cc], 6), np.repeat(pcur[cc], 6)
    c = len(c_prev)
    cols = {
        "SK_ID_PREV": c_prev,
        "SK_ID_CURR": c_cur,
        "MONTHS_BALANCE": -rng.integers(1, 96, c),
        "AMT_BALANCE": rng.exponential(50000, c).round(1),
        "AMT_CREDIT_LIMIT_ACTUAL": rng.choice([45000, 90000, 180000], c),
    }
    for col in [
        "AMT_DRAWINGS_ATM_CURRENT",
        "AMT_DRAWINGS_CURRENT",
        "AMT_DRAWINGS_OTHER_CURRENT",
        "AMT_DRAWINGS_POS_CURRENT",
        "AMT_INST_MIN_REGULARITY",
        "AMT_PAYMENT_CURRENT",
        "AMT_PAYMENT_TOTAL_CURRENT",
        "AMT_RECEIVABLE_PRINCIPAL",
        "AMT_RECIVABLE",
        "AMT_TOTAL_RECEIVABLE",
        "CNT_DRAWINGS_ATM_CURRENT",
        "CNT_DRAWINGS_CURRENT",
        "CNT_DRAWINGS_OTHER_CURRENT",
        "CNT_DRAWINGS_POS_CURRENT",
        "CNT_INSTALMENT_MATURE_CUM",
    ]:
        cols[col] = np.where(rng.random(c) < 0.2, np.nan, rng.exponential(1000, c).round(1))
    cols["NAME_CONTRACT_STATUS"] = _pick(rng, ["Active", "Completed"], c)
    cols["SK_DPD"] = rng.poisson(0.2, c)
    cols["SK_DPD_DEF"] = rng.poisson(0.05, c)
    pl.DataFrame(cols, strict=False).write_csv(raw_dir / "credit_card_balance.csv")


if __name__ == "__main__":
    import sys

    write_synthetic(Path(sys.argv[1]))
