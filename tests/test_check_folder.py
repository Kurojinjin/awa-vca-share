"""保存先 results/YYYY-MM-DD/<名前>/HHMMSS/ と、検証フォルダ・日付フォルダの README.md の記録。"""
import os
import re

import pytest

from awa_vca import check_folder


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path))
    return tmp_path


def read(path):
    with open(path) as f:
        return f.read()


def group_readme(folder):
    return read(os.path.join(os.path.dirname(folder), "README.md"))


def day_readme(folder):
    return read(os.path.join(os.path.dirname(os.path.dirname(folder)), "README.md"))


def fixed_clock(when):
    class Fixed(check_folder.datetime):
        @classmethod
        def now(cls, tz=None):
            return when
    return Fixed


def started_at(folder):
    day, run = os.path.basename(os.path.dirname(os.path.dirname(folder))), os.path.basename(folder)
    return check_folder.datetime.strptime(f"{day} {run}", "%Y-%m-%d %H%M%S").replace(tzinfo=check_folder.JST)


def test_layout_and_completed(results_dir):
    with check_folder.run_folder("demo", "テスト") as folder:
        assert "| 実行中 |" in group_readme(folder) and "| 実行中 |" in day_readme(folder)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}/demo/\d{6}", os.path.relpath(folder, results_dir))
    for readme in (group_readme(folder), day_readme(folder)):
        assert "| 完了 |" in readme and "実行中" not in readme


def test_failure_is_recorded_and_raised(results_dir):
    with pytest.raises(RuntimeError):
        with check_folder.run_folder("broken", "失敗の記録") as folder:
            raise RuntimeError("boom")
    assert "| 失敗 |" in group_readme(folder) and "| 失敗 |" in day_readme(folder)


def test_existing_folder_is_not_reused(results_dir, monkeypatch):
    with check_folder.run_folder("same", "1 回目") as folder:
        pass
    monkeypatch.setattr(check_folder, "datetime", fixed_clock(started_at(folder)))
    with pytest.raises(FileExistsError):
        with check_folder.run_folder("same", "2 回目"):
            pass


def test_runs_of_one_check_share_the_check_folder(results_dir, monkeypatch):
    first_time = check_folder.datetime(2026, 11, 17, 10, 0, 0, tzinfo=check_folder.JST)
    monkeypatch.setattr(check_folder, "datetime", fixed_clock(first_time))
    with check_folder.run_folder("check", "1 回目") as first:
        pass
    monkeypatch.setattr(check_folder, "datetime", fixed_clock(first_time.replace(second=5)))
    with check_folder.run_folder("check", "2 回目") as second:
        pass
    assert os.path.dirname(first) == os.path.dirname(second)
    runs = [line for line in group_readme(second).splitlines() if line.startswith("| 10:")]
    assert len(runs) == 2
    rows = [line for line in day_readme(second).splitlines() if "[check/]" in line]
    assert len(rows) == 1 and "2 回目" in rows[0] and "100005" in rows[0]


def test_two_checks_share_the_day_folder(results_dir):
    with check_folder.run_folder("first", "a") as a:
        pass
    with check_folder.run_folder("second", "b") as b:
        pass
    if os.path.dirname(os.path.dirname(a)) == os.path.dirname(os.path.dirname(b)):   # 日付をまたがなければ同じ日付フォルダ
        readme = day_readme(a)
        assert "[first/]" in readme and "[second/]" in readme
