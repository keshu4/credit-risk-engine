from __future__ import annotations

import polars as pl

from credit_risk_engine.config import INTERIM_DIR, RAW_DIR, TABLES
from credit_risk_engine.utils import log, setup_logging, stage


def convert_table(name: str, filename: str) -> None:
    src, dst = RAW_DIR / filename, INTERIM_DIR / f"{name}.parquet"
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        log.info("skip %-24s (parquet is up to date)", name)
        return
    lf = pl.scan_csv(src, infer_schema_length=None)
    casts = []
    for col, dtype in lf.collect_schema().items():
        if dtype == pl.Float64:
            casts.append(pl.col(col).cast(pl.Float32).fill_nan(None))
        elif dtype == pl.Int64:
            casts.append(pl.col(col).cast(pl.Int32))
    tmp = dst.with_name(dst.name + ".part")
    lf.with_columns(casts).sink_parquet(tmp)
    tmp.replace(dst)
    log.info(
        "wrote %-24s %6.1f MB csv -> %6.1f MB parquet",
        name,
        src.stat().st_size / 1e6,
        dst.stat().st_size / 1e6,
    )


def main() -> None:
    setup_logging()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    with stage("convert CSV -> Parquet"):
        for name, spec in TABLES.items():
            convert_table(name, spec.filename)


if __name__ == "__main__":
    main()
