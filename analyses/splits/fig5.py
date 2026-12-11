"""Fig5AB の N2 の記録単位 CV の分割表を作る（docs/coupled/fig5_coupled_plan.md 2 節、2026-12-04 利用者が承認）。

読むのは data/fig5_refit_recordings.csv（117 記録、10⁻⁹〜10⁻⁵）のメタデータだけ。波形は読まない。作った後は変えない（既にあれば止まる）。
作り方は analyses/splits/fig1d.py（Fig1D）と同じ（濃度ごとに層化、セット s = 1..5、分割 seed = 2026120410 + s、同じ Generator を固定の順で使う）。違いは 1 点だけ：
    記録の数が fold の数で割り切れないので、並べ替えた後、余りを先頭の fold から 1 本ずつ配る（np.array_split と同じ大きさ）。
    濃度ごとの数 18・30・21・29・19 → 外側 4 fold の評価側は濃度ごとに 4〜8 本。
出力：data/fig5_record_cv/splits.csv（Fig1D と同じ列）、manifest.json（sha256、作成時刻 JST、このスクリプトの sha256、パラメータ）。
使い方：python -m analyses.splits.fig5
"""
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from awa_vca.base import data
from awa_vca.record_cv import data as rd
from awa_vca.check_folder import JST

RECORDINGS = "data/fig5_refit_recordings.csv"
OUT_DIR = "data/fig5_record_cv"
N_SETS = 5
SPLIT_SEED_BASE = 2026120410
EXPECTED_COUNTS = {-9: 18, -8: 30, -7: 21, -6: 29, -5: 19}


def assign_blocks(ids: list, rng: np.random.Generator, n_blocks: int) -> dict:
    """ids（名前の昇順）を rng.permutation で並べ替え、np.array_split の大きさ（余りは先頭の fold から 1 本ずつ）で fold 1..n_blocks へ。{id: fold}。"""
    order = rng.permutation(len(ids))
    return {ids[i]: block + 1 for block, part in enumerate(np.array_split(order, n_blocks)) for i in part}


def split_set_table(pairs: pd.DataFrame, split_set: int) -> pd.DataFrame:
    """1 セット分の長い表（4 fold × 117 行）。引く順は record_cv_splits.split_set_table と同じ。"""
    seed = SPLIT_SEED_BASE + split_set
    rng = np.random.default_rng(seed)
    by_c = {c: sorted(pairs[pairs.log10_concentration == c].recording_id) for c in rd.CONCENTRATIONS}
    outer = {}
    for c in rd.CONCENTRATIONS:
        outer.update(assign_blocks(by_c[c], rng, rd.N_OUTER))
    rows = []
    for fold in range(1, rd.N_OUTER + 1):
        inner = {}
        for c in rd.CONCENTRATIONS:
            inner.update(assign_blocks([i for i in by_c[c] if outer[i] != fold], rng, rd.N_INNER))
        for c in rd.CONCENTRATIONS:
            for pair_id in by_c[c]:
                train = outer[pair_id] != fold
                rows.append(dict(split_set=split_set, split_seed=seed, outer_fold=fold, pair_id=pair_id, log10_concentration=c,
                                 role=rd.OUTER_TRAIN if train else rd.OUTER_EVAL, inner_fold=inner[pair_id] if train else None))
    return pd.DataFrame(rows).sort_values(["outer_fold", "pair_id"]).reset_index(drop=True)


def all_splits(pairs: pd.DataFrame) -> pd.DataFrame:
    table = pd.concat([split_set_table(pairs, s) for s in range(1, N_SETS + 1)], ignore_index=True)
    table["inner_fold"] = table["inner_fold"].astype("Int64")
    return table[rd.SPLIT_COLUMNS]


def main() -> int:
    pairs = data.load_recordings(RECORDINGS, roles=("refit",))
    counts = pairs.log10_concentration.astype(int).value_counts().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"濃度ごとの記録数が計画と違う: {counts}")
    os.makedirs(OUT_DIR)
    splits = all_splits(pairs)
    path = os.path.join(OUT_DIR, "splits.csv")
    splits.to_csv(path, index=False)
    manifest = dict(created_jst=datetime.now(JST).isoformat(timespec="seconds"), script_sha256=data.file_sha256("analyses/splits/fig5.py"),
                    recordings=RECORDINGS, recordings_sha256=data.file_sha256(RECORDINGS), files={"splits.csv": data.file_sha256(path)},
                    parameters=dict(counts={str(k): v for k, v in EXPECTED_COUNTS.items()}, n_sets=N_SETS, n_outer=rd.N_OUTER, n_inner=rd.N_INNER,
                                    seeds={str(s): SPLIT_SEED_BASE + s for s in range(1, N_SETS + 1)},
                                    method="analyses/splits/fig1d.py と同じ層化・引く順。余りは np.array_split の大きさで先頭の fold から 1 本ずつ"))
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print(splits.groupby(["split_set", "outer_fold", "role"]).size().unstack().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
