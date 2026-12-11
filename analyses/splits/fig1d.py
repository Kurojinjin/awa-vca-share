"""記録単位 CV の分割表と候補集合（上流の点 U・U_B）を作り、manifest に sha256 を記録する（docs/voltage/v_record_cv_inner_plan.md 2 節）。

読むのは data/recordings.csv の対応表（メタデータ）だけ。波形の CSV は読まない。作った後は変えない（既に同名のファイルがあれば止まる）。
対象：Fig1D・N2 の 64 ペア（pair_id = recording_id。V の列と Ca の列は同じ行にあり、同じ fold に入る）。濃度（log10）ごとの数は 8・16・16・8・16。

分割の作り方（セット s = 1..5、分割 seed = 2026112310 + s）：
    rng = default_rng(分割 seed)（セットの中で同じ Generator を最後まで使う。引く順は下のとおりで固定）
    外側：濃度 c = −9..−5 の順に、c の pair_id を名前の昇順に並べ、rng.permutation で並べ替え、先頭から n_c/4 本ずつを外側 fold 1..4 へ（2・4・4・2・4 本ずつ）
    内側：外側 fold f = 1..4 の順に、c = −9..−5 の順に、外側学習（f 以外）の c の pair_id を名前の昇順に並べ、rng.permutation で並べ替え、
          先頭から (外側学習の c の数)/3 本ずつを内側 fold 1..3 へ（2・4・4・2・4 本ずつ）
分割表 splits.csv は長い形：行 = (split_set, split_seed, outer_fold, pair_id, log10_concentration, role, inner_fold)、5 セット × 4 fold × 64 ペア = 1,280 行。
role = outer_train（inner_fold 1〜3）/ outer_eval（inner_fold は空）。

候補集合：U = (α, input_scale)（Sobol d = 2、seed 2026112301）、U_B = (α_S, α_V, input_scale, inter_scale)（Sobol d = 4、seed 2026112302）。
全座標とも [0.01, 1] の対数一様、scrambled Sobol の random_base2(m = 7) の 128 点。先頭の点を除かず、並べ替えない。U_D = U の先頭 2 点。

出力（out_dir、既定 data/record_cv/）：splits.csv、upstream_points.csv、upstream_points_two_stage.csv、manifest.json（各ファイルの sha256、作成時刻 JST、
このスクリプトの sha256、生成の全パラメータ、β 35 点・B_D・G_v の具体値、B のノード数と読み出し）。
使い方：python -m analyses.splits.fig1d [out_dir]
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

N_SETS = 5
SPLIT_SEED_BASE = 2026112310
UPSTREAM_SEED, TWO_STAGE_SEED = 2026112301, 2026112302
UPSTREAM_NAMES = ["alpha", "input_scale"]
TWO_STAGE_NAMES = ["alpha_s", "alpha_v", "input_scale", "inter_scale"]
FILES = ["splits.csv", "upstream_points.csv", "upstream_points_two_stage.csv", "manifest.json"]


# ---------------------------------------------------------------- 分割
def assign_blocks(ids: list, rng: np.random.Generator, n_blocks: int) -> dict:
    """ids（名前の昇順）を rng.permutation で並べ替え、先頭から len(ids)/n_blocks 本ずつを fold 1..n_blocks へ。{id: fold}。"""
    if len(ids) % n_blocks != 0:
        raise ValueError(f"{len(ids)} 本は {n_blocks} ブロックに等分できない")
    size = len(ids) // n_blocks
    return {ids[i]: position // size + 1 for position, i in enumerate(rng.permutation(len(ids)))}


def split_set_table(pairs: pd.DataFrame, split_set: int) -> pd.DataFrame:
    """1 セット分の長い表（4 fold × 64 行）。"""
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


# ---------------------------------------------------------------- 候補集合
def points_table(names: list, seed: int, m: int) -> pd.DataFrame:
    """列：index、座標（names）、Sobol の生の点 u_<name>。座標の値の検査（有限・正・α ≤ 1）をしてから返す。"""
    u, values = rd.upstream_points(len(names), seed, m)
    rd.check_point_values(values, names)
    table = pd.DataFrame(values, columns=names)
    table.insert(0, "index", np.arange(len(table)))
    for i, name in enumerate(names):
        table[f"u_{name}"] = u[:, i]
    return table


# ---------------------------------------------------------------- 作成
def create(out_dir: str, recordings_path: str, m: int, candidates: dict) -> dict:
    """out_dir に 4 つのファイルを作る。既にどれかあれば何も書かずに止まる。m：Sobol の 2^m 点、candidates：β・G_v などの具体値（rd.candidate_parameters()）。返り値：manifest。"""
    existing = [f for f in FILES if os.path.exists(os.path.join(out_dir, f))]
    if existing:
        raise FileExistsError(f"{out_dir} に既にある（上書きしない）: {existing}")
    pairs = rd.pair_table(recordings_path)
    os.makedirs(out_dir, exist_ok=True)
    all_splits(pairs).to_csv(os.path.join(out_dir, "splits.csv"), index=False)
    points_table(UPSTREAM_NAMES, UPSTREAM_SEED, m).to_csv(os.path.join(out_dir, "upstream_points.csv"), index=False)
    points_table(TWO_STAGE_NAMES, TWO_STAGE_SEED, m).to_csv(os.path.join(out_dir, "upstream_points_two_stage.csv"), index=False)
    manifest = dict(
        created_jst=datetime.now(JST).isoformat(timespec="seconds"),
        script_sha256=data.file_sha256(os.path.abspath(__file__)),
        recordings=recordings_path, recordings_sha256=data.file_sha256(recordings_path),
        files={f: data.file_sha256(os.path.join(out_dir, f)) for f in FILES[:3]},
        parameters=dict(
            pairs=dict(panel="Fig1D", genotype="N2", counts={str(c): n for c, n in rd.EXPECTED_COUNTS.items()}, n_pairs=64),
            split=dict(n_sets=N_SETS, seeds={str(s): SPLIT_SEED_BASE + s for s in range(1, N_SETS + 1)}, n_outer=rd.N_OUTER, n_inner=rd.N_INNER,
                       method="docstring の分割の作り方（濃度ごとの層化、同じ Generator、固定の順）"),
            sobol=dict(m=m, n_points=2 ** m, scramble=True, bounds=list(rd.POINT_BOUNDS), scale="対数一様", first_point_dropped=False, reordered=False,
                       upstream=dict(d=2, seed=UPSTREAM_SEED, names=UPSTREAM_NAMES), two_stage=dict(d=4, seed=TWO_STAGE_SEED, names=TWO_STAGE_NAMES),
                       n_d_points=2, d_points="U の先頭 2 点"),
            candidates=candidates))
    with open(os.path.join(out_dir, "manifest.json"), "x") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    return manifest


if __name__ == "__main__":
    create(sys.argv[1] if len(sys.argv) > 1 else "data/record_cv", "data/recordings.csv", rd.SOBOL_BASE2_EXPONENT, rd.candidate_parameters())
