import zipfile

from credit_risk_engine.config import TableSpec
from credit_risk_engine.data.download import count_rows, extract_csvs, verify


def test_count_rows_handles_missing_trailing_newline(tmp_path):
    with_nl = tmp_path / "a.csv"
    with_nl.write_text("id,x\n1,2\n3,4\n")
    without_nl = tmp_path / "b.csv"
    without_nl.write_text("id,x\n1,2\n3,4")
    assert count_rows(with_nl) == count_rows(without_nl) == 2


def test_extract_is_flat_csv_only_and_cannot_escape(tmp_path):
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("nested/dir/a.csv", "id\n1\n")
        zf.writestr("../evil.csv", "id\n1\n")
        zf.writestr("readme.txt", "not a csv")
    raw = tmp_path / "raw"
    raw.mkdir()

    extract_csvs(zip_path, raw)

    assert sorted(p.name for p in raw.iterdir()) == ["a.csv", "evil.csv"]
    assert not (tmp_path / "evil.csv").exists()


def test_verify_reports_shape_mismatch_and_missing(tmp_path):
    (tmp_path / "t.csv").write_text("a,b,c\n1,2,3\n")
    tables = {"t": TableSpec("t.csv", 5, 3), "gone": TableSpec("gone.csv", 1, 1)}
    problems = verify(tmp_path, tables)
    assert problems == ["t.csv: 1 rows x 3 cols, expected 5 x 3", "gone.csv: missing"]
