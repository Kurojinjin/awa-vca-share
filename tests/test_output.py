"""保存先 results/YYYY-MM-DD/HHMMSS_<名前>/ と、日付フォルダの README.md の記録。"""
import os
import re

import pytest

from awa_vca import output


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(output, "RESULTS", str(tmp_path))
    return tmp_path


def read_readme(folder):
    with open(os.path.join(os.path.dirname(folder), "README.md")) as f:
        return f.read()


def test_layout_and_completed(results_dir):
    with output.run_folder("demo", "テスト") as folder:
        assert "| 実行中 |" in read_readme(folder)
    relative = os.path.relpath(folder, results_dir)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}/\d{6}_demo", relative)
    readme = read_readme(folder)
    assert "| 完了 |" in readme and "実行中" not in readme


def test_failure_is_recorded_and_raised(results_dir):
    with pytest.raises(RuntimeError):
        with output.run_folder("broken", "失敗の記録") as folder:
            raise RuntimeError("boom")
    assert "| 失敗 |" in read_readme(folder)


def test_existing_folder_is_not_reused(results_dir, monkeypatch):
    with output.run_folder("same", "1 回目") as folder:
        pass
    fixed = output.datetime.strptime(os.path.basename(os.path.dirname(folder)) + " " + os.path.basename(folder)[:6],
                                     "%Y-%m-%d %H%M%S").replace(tzinfo=output.JST)

    class Frozen(output.datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr(output, "datetime", Frozen)
    with pytest.raises(FileExistsError):
        with output.run_folder("same", "2 回目"):
            pass


def test_two_runs_share_the_day_folder(results_dir):
    with output.run_folder("first", "a") as a:
        pass
    with output.run_folder("second", "b") as b:
        pass
    if os.path.dirname(a) == os.path.dirname(b):          # 日付をまたがなければ同じ日付フォルダ
        readme = read_readme(a)
        assert "first" in readme and "second" in readme
