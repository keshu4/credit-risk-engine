from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from credit_risk_engine.config import COMPETITION, RAW_DIR, TABLES, TableSpec

log = logging.getLogger(__name__)

ZIP_NAME = f"{COMPETITION}.zip"
CHUNK = 1 << 24
RULES_URL = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"


class DataError(RuntimeError):
    pass


def count_rows(path: Path) -> int:
    newlines, last = 0, b""
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            newlines += chunk.count(b"\n")
            last = chunk[-1:]
    lines = newlines + (1 if last not in (b"", b"\n") else 0)
    return max(lines - 1, 0)


def count_cols(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        return len(f.readline().rstrip("\r\n").split(","))


def verify(raw_dir: Path, tables: dict[str, TableSpec]) -> list[str]:
    problems: list[str] = []
    for spec in tables.values():
        path = raw_dir / spec.filename
        if not path.exists():
            problems.append(f"{spec.filename}: missing")
            continue
        rows, cols = count_rows(path), count_cols(path)
        if (rows, cols) != (spec.rows, spec.cols):
            problems.append(
                f"{spec.filename}: {rows:,} rows x {cols} cols, "
                f"expected {spec.rows:,} x {spec.cols}"
            )
        else:
            log.info("ok  %-28s %12s rows x %3d cols", spec.filename, f"{rows:,}", cols)
    return problems


def download_zip(raw_dir: Path) -> Path:
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        raise DataError("Kaggle CLI not found on PATH. Install it with: uv tool install kaggle")
    zip_path = raw_dir / ZIP_NAME
    log.info("downloading %s (~690 MB) into %s", ZIP_NAME, raw_dir)
    result = subprocess.run([kaggle, "competitions", "download", COMPETITION, "-p", str(raw_dir)])
    if result.returncode != 0 or not zipfile.is_zipfile(zip_path):
        raise DataError(
            "Kaggle download failed. A '403 Forbidden' means you have not accepted the "
            f"competition rules yet: open {RULES_URL}, accept, then re-run."
        )
    return zip_path


def extract_csvs(zip_path: Path, raw_dir: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir() or not member.filename.lower().endswith(".csv"):
                continue
            target = raw_dir / Path(member.filename).name
            if target.exists() and target.stat().st_size == member.file_size:
                log.info("skip %s (already extracted)", target.name)
                continue
            tmp = target.with_name(target.name + ".part")
            with zf.open(member) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            tmp.replace(target)
            log.info("extracted %-36s %8.1f MB", target.name, member.file_size / 1e6)


def ensure_raw_data(raw_dir: Path = RAW_DIR, keep_zip: bool = False) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing = [s.filename for s in TABLES.values() if not (raw_dir / s.filename).exists()]

    if missing:
        nested = sorted({p.parent for name in missing for p in raw_dir.glob(f"*/{name}")})
        if nested:
            raise DataError(
                f"The CSV files are inside {nested[0]}, but they must sit directly in {raw_dir}. "
                f'Move them with:  mv "{nested[0]}"/*.csv "{raw_dir}"/'
            )
        zip_path = raw_dir / ZIP_NAME
        if zip_path.exists() and not zipfile.is_zipfile(zip_path):
            raise DataError(
                f"{zip_path} exists but is incomplete. If a download is still running in "
                "another terminal, wait for it to finish; otherwise delete the file and re-run."
            )
        if not zip_path.exists():
            download_zip(raw_dir)
        extract_csvs(zip_path, raw_dir)
        if not keep_zip:
            zip_path.unlink()
            log.info("deleted %s (pass --keep-zip to keep it)", zip_path.name)

    problems = verify(raw_dir, TABLES)
    if problems:
        raise DataError(
            "Raw data failed verification:\n  - "
            + "\n  - ".join(problems)
            + f"\nDelete the listed CSVs in {raw_dir} and re-run to re-extract them."
        )
    total_gb = sum((raw_dir / s.filename).stat().st_size for s in TABLES.values()) / 1e9
    log.info("all %d tables verified, %.2f GB on disk", len(TABLES), total_gb)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and check the Home Credit data.")
    parser.add_argument("--keep-zip", action="store_true", help="keep the zip after extracting")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s", datefmt="%H:%M:%S"
    )
    try:
        ensure_raw_data(keep_zip=args.keep_zip)
    except DataError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
