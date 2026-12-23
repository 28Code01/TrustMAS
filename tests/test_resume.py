import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.resume import finished_rows


def test_keeps_finished_and_drops_cut_off_or_unreachable_rows(tmp_path):
    f = tmp_path / "r.csv"
    f.write_text("id,pred,error\n0,5,\n1,,ReadTimeout\n2,,ConnectionError\n3,7")
    assert [r["id"] for r in finished_rows(f)] == ["0", "1"]
    assert [r["id"] for r in finished_rows(f, lambda r: r["pred"] == "5")] == ["0"]


def test_missing_file_means_nothing_done(tmp_path):
    assert finished_rows(tmp_path / "none.csv") == []
