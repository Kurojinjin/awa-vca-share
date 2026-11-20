"""data/source/ の全ファイルの保管台帳 data/source_manifest.csv を作り、移行前の hash と照合する。

使い方（リポジトリの根から）:
    python data/build_source_manifest.py legacy/DATA_SHA256SUMS_before_move.txt

台帳の列: path, bytes, sha256, lineage, kind, note
- lineage・note は旧台帳 data/source/raw/MANIFEST.csv に載っていればそれを使い、載っていないファイルは下の規則で付ける。
- kind: measured（実測の配布物・研究室の記録）, conversion（実測を別形式へ変換したもの）, derived（前任者の派生物。実測の代わりに使わない）, document
移行前の hash（引数のファイル）とパス・内容が 1 つでも食い違えば、台帳を書かずに終了する。
"""
import hashlib
import os
import sys

import pandas as pd

SOURCE = "data/source"
OLD_MANIFEST = "data/source/raw/MANIFEST.csv"

# 旧台帳に無いファイルの分類（パスの先頭で判定。上から順に最初に当たったもの）
RULES = [
    ("input/Original_Data_csv/", "qir_csv_conversion", "conversion",
     "Original_Data の xlsx を CSV に変換した生成物（旧 data/raw/README.md）。B1 が読むのはこの Figure1D"),
    ("raw/external/liu2018/extracted/", "liu2018_public_extracted", "measured",
     "liu2018 の配布 ZIP を展開したもの（ZIP から再生成できる）"),
    ("input/input_pattern.json", "legacy_derived", "derived", "刺激パターンの定義（p2 = フレーム 200〜399）。テストで刺激の位置を照合する"),
    ("input/data", "legacy_derived", "derived", "前任者の学習用派生物。実測データの代わりに使わない"),
    ("input/create_fig4_AC_json.py", "legacy_derived", "document", "前任者の変換スクリプト"),
    ("input/メモ", "legacy_note", "document", "前任者のメモ"),
    ("raw/", "raw_ledger", "document", "旧台帳と説明"),
]
KIND_OF_LINEAGE = {"qir_public": "measured", "qir_public_copy": "measured", "lab_2021": "measured", "liu2018_public": "measured"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def old_path(path: str) -> str:
    """data/source/ の中のパス → 移行前（旧リポジトリと同じ相対パス）。"""
    rel = os.path.relpath(path, SOURCE)
    return rel if rel.startswith("input/") else "data/" + rel


def classify(rel: str, ledger: dict) -> tuple:
    if old_path(os.path.join(SOURCE, rel)) in ledger:
        row = ledger[old_path(os.path.join(SOURCE, rel))]
        return row["lineage"], KIND_OF_LINEAGE[row["lineage"]], row["notes"]
    for prefix, lineage, kind, note in RULES:
        if rel.startswith(prefix):
            return lineage, kind, note
    raise ValueError(f"分類の規則が無いファイル: {rel}")


def main(before_file: str) -> None:
    before = {}
    for line in open(before_file, encoding="utf-8"):
        digest, path = line.rstrip("\n").split("  ", 1)
        before[path] = digest
    ledger = {r.current_path: r for _, r in pd.read_csv(OLD_MANIFEST).fillna("").iterrows()}

    rows = []
    for folder, _, files in os.walk(SOURCE):
        for name in sorted(files):
            path = os.path.join(folder, name)
            rel = os.path.relpath(path, SOURCE)
            lineage, kind, note = classify(rel, ledger)
            rows.append(dict(path=path, bytes=os.path.getsize(path), sha256=sha256(path), lineage=lineage, kind=kind, note=note))
    table = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)

    now = {old_path(p): d for p, d in zip(table.path, table.sha256)}
    missing = sorted(set(before) - set(now))
    extra = sorted(set(now) - set(before))
    changed = sorted(p for p in set(before) & set(now) if before[p] != now[p])
    if missing or extra or changed:
        raise SystemExit(f"移行前と一致しない: 欠け {missing[:5]}、増え {extra[:5]}、内容の違い {changed[:5]}")

    table.to_csv("data/source_manifest.csv", index=False)
    print(f"{len(table)} files, {table.bytes.sum() / 1e9:.2f} GB; all match {before_file}")
    print(table.groupby(["kind", "lineage"]).agg(files=("path", "size"), MB=("bytes", lambda b: round(b.sum() / 1e6, 1))))


if __name__ == "__main__":
    main(sys.argv[1])
