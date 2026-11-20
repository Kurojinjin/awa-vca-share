"""結果の保存先（2026-11-17 から）：results/YYYY-MM-DD/<検証の名前>/HHMMSS/（日付・時刻は実行開始時の JST）。

同じ日の同じ検証は 1 つの検証フォルダにまとめ、実行ごとに時刻のサブフォルダを作る。
- 検証フォルダの README.md：実行ごとの開始時刻・実行フォルダ・目的・状態（実行中 → 完了 / 失敗）。
- 日付フォルダの README.md：検証ごとに 1 行（最後の実行の時刻・目的・状態）。
既にあるフォルダには書かない（os.makedirs が止まる）。

awa_vca/output.py（移行前の形 HHMMSS_<名前>/）は、凍結の manifest に sha256 が記録されているので変えない。
新しいスクリプトはこちらを使う。既存の結果フォルダは動かさない（2026-11-17、利用者の判断）。

使い方:
    with check_folder.run_folder("peak_1e6_diagnostics", "10⁻⁶ の山の切り分け") as folder:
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
    """実行フォルダを作り、検証フォルダと日付フォルダの README.md に記録する。終了時に状態を書き換える。"""
    if not name or "/" in name or " " in name:
        raise ValueError(f"検証の名前は空白と / を含まない短い名前にする: {name!r}")
    started = datetime.now(JST)
    day_folder = os.path.join(RESULTS, started.strftime("%Y-%m-%d"))
    group_folder = os.path.join(day_folder, name)
    run = started.strftime("%H%M%S")
    folder = os.path.join(group_folder, run)
    os.makedirs(folder)
    row = dict(time=started.strftime("%H:%M:%S"), purpose=purpose.replace("|", "／"))
    record(day_folder, group_folder, name, run, row, "実行中")
    try:
        yield folder
    except BaseException:
        record(day_folder, group_folder, name, run, row, "失敗")
        raise
    record(day_folder, group_folder, name, run, row, "完了")


def record(day_folder: str, group_folder: str, name: str, run: str, row: dict, status: str) -> None:
    """検証フォルダの README に実行の行を、日付フォルダの README に検証の行（最後の実行）を書く。"""
    write_row(group_folder, f"# {os.path.basename(day_folder)} {name}", f"[{run}]",
              f"| {row['time']} | [{run}]({run}/) | {row['purpose']} | {status} |")
    write_row(day_folder, f"# {os.path.basename(day_folder)} の実行結果", f"[{name}/]",
              f"| {row['time']} | [{name}/]({name}/)（最後の実行 {run}） | {row['purpose']} | {status} |")


def write_row(folder: str, title: str, marker: str, new_line: str) -> None:
    """folder/README.md の表で、marker を含む行を new_line に書き換える（無ければ末尾に足す）。"""
    path = os.path.join(folder, "README.md")
    if os.path.exists(path):
        with open(path) as f:
            lines = f.read().splitlines()
    else:
        lines = [title, ""] + TABLE_HEADER
    matches = [i for i, line in enumerate(lines) if marker in line]
    if matches:
        lines[matches[0]] = new_line
    else:
        lines.append(new_line)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
