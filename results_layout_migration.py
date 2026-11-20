"""結果フォルダを results/YYYY-MM-DD/HHMMSS_<名前>/ から results/YYYY-MM-DD/<名前>/HHMMSS/ へ移す（2026-11-17、利用者の指示）。

使い方（リポジトリの根から）:
    python results_layout_migration.py      # 対応表と影響の一覧だけを作る（何も動かさない）

2026-11-17 に試し（dry run）だけを行い、利用者の判断（案 1）で移動はしないことにした。
sha256 が凍結の manifest などに記録されたファイル（保護ファイル）が 130 あり、移動すると、凍結の照合か参照のどちらかが壊れるため。
移動・書き換えの処理は削除した。この試しの記録は results/2026-11-17/results_layout_dry_run/ にある。

- 対応表：results/2026-*/HHMMSS_<名前>（ディレクトリ）→ results/2026-*/<名前>/HHMMSS。日付フォルダ直下の他のファイル（ログ・pid）は動かさない。
- パスの書き換え：リポジトリのテキストファイル（data/source・legacy・.git・logs を除く）の中の「日付/HHMMSS_<名前>」を「日付/<名前>/HHMMSS」に置き換える。
  ただし、sha256 がどこかに記録されているファイル（保護ファイル）の中身は書き換えない。保護ファイルの中の古いパスは一覧に残す。
- 対応表と影響の一覧は awa_vca.check_folder.run_folder の結果フォルダに保存する。
"""
import argparse
import csv
import hashlib
import os
import re

from awa_vca import check_folder

RESULTS = "results"
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RUN = re.compile(r"^(\d{6})_([A-Za-z0-9_]+)$")
OLD_REF = re.compile(r"(\d{4}-\d{2}-\d{2})/(\d{6})_([A-Za-z0-9_]+)")
SKIP_DIRS = {".git", "legacy", "logs", "__pycache__", ".claude", os.path.join("data", "source")}
TEXT_EXT = {".py", ".md", ".json", ".csv", ".jsonl", ".sh", ".txt", ".html", ".tsv", ".yaml", ".yml", ".note", ".logpath", ".current"}
SHA = re.compile(r"\b[0-9a-f]{64}\b")
MAX_TEXT = 200 * 1024 * 1024


def mapping() -> list:
    """[(日付, HHMMSS, 名前, 古いパス, 新しいパス)]。新しいパスが既にあれば止まる。"""
    rows = []
    for day in sorted(os.listdir(RESULTS)):
        if not DAY.match(day):
            continue
        for entry in sorted(os.listdir(os.path.join(RESULTS, day))):
            m = RUN.match(entry)
            old = os.path.join(RESULTS, day, entry)
            if not (m and os.path.isdir(old)):
                continue
            new = os.path.join(RESULTS, day, m.group(2), m.group(1))
            if os.path.exists(new):
                raise FileExistsError(new)
            rows.append((day, m.group(1), m.group(2), old, new))
    names = {(r[0], r[2]) for r in rows}
    for day, name in names:
        if os.path.exists(os.path.join(RESULTS, day, name)) and not os.path.isdir(os.path.join(RESULTS, day, name)):
            raise FileExistsError(f"検証フォルダの名前がファイルと衝突する: {day}/{name}")
    return rows


def text_files() -> list:
    out = []
    for root, dirs, files in os.walk("."):
        rel = os.path.relpath(root, ".")
        dirs[:] = [d for d in dirs if os.path.normpath(os.path.join(rel, d)) not in SKIP_DIRS and d not in SKIP_DIRS]
        for f in files:
            if os.path.splitext(f)[1] in TEXT_EXT or f == "README":
                path = os.path.normpath(os.path.join(rel, f))
                if os.path.getsize(path) <= MAX_TEXT:
                    out.append(path)
    return out


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_text(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        return None


def protected_files(texts: dict, candidates: list) -> set:
    """中身に古いパスを含むファイルのうち、sha256 がどこかのテキストに記録されているもの。"""
    recorded = set()
    for content in texts.values():
        recorded.update(SHA.findall(content))
    return {p for p in candidates if sha256(p) in recorded}


def replace_refs(content: str, known: set) -> tuple:
    """既知の (日付, HHMMSS, 名前) の参照だけを置き換える。返り値：新しい中身、置き換えた数、未知の参照。"""
    count, unknown = 0, []

    def sub(m):
        nonlocal count
        key = (m.group(1), m.group(2), m.group(3))
        if key not in known:
            unknown.append(m.group(0))
            return m.group(0)
        count += 1
        return f"{m.group(1)}/{m.group(3)}/{m.group(2)}"
    return OLD_REF.sub(sub, content), count, unknown


def plan(rows: list) -> dict:
    known = {(d, t, n) for d, t, n, _, _ in rows}
    texts = {}
    for p in text_files():
        content = read_text(p)
        if content is not None and OLD_REF.search(content):
            texts[p] = content
    all_texts = {p: read_text(p) for p in text_files()}
    all_texts = {p: c for p, c in all_texts.items() if c is not None}
    protected = protected_files(all_texts, list(texts))
    edits, unknown_refs = [], []
    for p, content in sorted(texts.items()):
        new, count, unknown = replace_refs(content, known)
        unknown_refs += [(p, u) for u in unknown]
        if count:
            edits.append((p, count, p in protected))
    return dict(edits=edits, unknown=unknown_refs, protected=protected)


def write_tables(folder: str, rows: list, impact: dict) -> None:
    with open(os.path.join(folder, "folder_mapping.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "time", "name", "old", "new"])
        w.writerows(rows)
    with open(os.path.join(folder, "reference_edits.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "n_references", "protected_not_rewritten"])
        w.writerows(impact["edits"])
    with open(os.path.join(folder, "unknown_references.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "reference"])
        w.writerows(impact["unknown"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    rows = mapping()
    impact = plan(rows)
    n_files = len(impact["edits"])
    n_refs = sum(e[1] for e in impact["edits"])
    print(f"移す結果フォルダ {len(rows)}、検証フォルダ {len({(r[0], r[2]) for r in rows})}")
    print(f"書き換えるファイル {n_files}（参照 {n_refs}）、うち保護ファイル（書き換えない）{sum(e[2] for e in impact['edits'])}")
    print(f"対応表に無い古い形の参照 {len(impact['unknown'])}")
    for p in sorted(impact["protected"]):
        print("  保護：", p)
    with check_folder.run_folder("results_layout_dry_run", "結果フォルダの形の移行の試し（対応表と影響の一覧。何も動かさない）") as folder:
        write_tables(folder, rows, impact)


if __name__ == "__main__":
    main()
