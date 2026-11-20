"""結果の保存先：results/YYYY-MM-DD/HHMMSS_<実行内容>/（日付・時刻は実行開始時の JST）。

日付フォルダ直下の README.md に、開始時刻・結果フォルダ・目的・状態（実行中 → 完了 / 失敗）の一覧を残す。
既にあるフォルダには書かない（os.makedirs が止まる）。

使い方:
    with output.run_folder("pilot", "B1 の学習・評価") as folder:
        ...  # folder に保存する。例外が出たら状態を「失敗」にして、例外はそのまま上げる
"""
import contextlib
import os
from datetime import datetime
from zoneinfo import ZoneInfo

RESULTS = "results"
JST = ZoneInfo("Asia/Tokyo")
TABLE_HEADER = ["| 開始（JST） | 結果フォルダ | 目的 | 状態 |", "|---|---|---|---|"]


@contextlib.contextmanager
def run_folder(name: str, purpose: str):
    """結果フォルダを作り、日付フォルダの README.md に記録する。終了時に状態を書き換える。"""
    if not name or "/" in name or " " in name:
        raise ValueError(f"実行内容の名前は空白と / を含まない短い名前にする: {name!r}")
    started = datetime.now(JST)
    day_folder = os.path.join(RESULTS, started.strftime("%Y-%m-%d"))
    subfolder = started.strftime("%H%M%S") + "_" + name
    folder = os.path.join(day_folder, subfolder)
    os.makedirs(folder)
    row = dict(time=started.strftime("%H:%M:%S"), subfolder=subfolder, purpose=purpose.replace("|", "／"))
    write_status(day_folder, row, "実行中")
    try:
        yield folder
    except BaseException:
        write_status(day_folder, row, "失敗")
        raise
    write_status(day_folder, row, "完了")


def write_status(day_folder: str, row: dict, status: str) -> None:
    """README.md の表で、その結果フォルダの行を書き換える（無ければ末尾に足す）。"""
    path = os.path.join(day_folder, "README.md")
    if os.path.exists(path):
        with open(path) as f:
            lines = f.read().splitlines()
    else:
        lines = [f"# {os.path.basename(day_folder)} の実行結果", ""] + TABLE_HEADER
    new_line = f"| {row['time']} | [{row['subfolder']}]({row['subfolder']}/) | {row['purpose']} | {status} |"
    marker = f"[{row['subfolder']}]"
    matches = [i for i, line in enumerate(lines) if marker in line]
    if matches:
        lines[matches[0]] = new_line
    else:
        lines.append(new_line)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
