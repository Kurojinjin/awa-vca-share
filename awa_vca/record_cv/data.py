"""記録単位 CV の候補集合・分割表の読み出し・外側学習の V の列だけの読み込み（docs/voltage/v_record_cv_inner_plan.md 0.1・2・3 節）。

- 候補集合：上流の点 U（α, input_scale）と U_B（α_S, α_V, input_scale, inter_scale）は、scrambled Sobol（random_base2）の点を対数一様に写したもの。
  β・G_v・B_D・遅延の長さは candidate_parameters に具体値を持つ（config と manifest に同じ値を保存する）。
- 分割表（data/record_cv/splits.csv）：行 = (split_set, outer_fold, pair_id)。role = outer_train / outer_eval、inner_fold は outer_train だけ（1〜3）。
  pair_id = recording_id。V と Ca は同じ行（同じペア）にあり、同じ fold に入る。
- 波形を読むのは read_outer_train だけ。外側学習の pair_id の V の列だけを usecols で読み、外側評価の列は読まない（読もうとすると止まる）。Ca は読まない。
配列：records (records, 600) %ΔF/F0（各記録の刺激前 200 フレームの平均を引いた y′）、log10_c (records,)。
"""
import numpy as np
import pandas as pd
from scipy.stats import qmc

from awa_vca.base import data
from awa_vca.voltage import metrics as vm

CONCENTRATIONS = [-9, -8, -7, -6, -5]
EXPECTED_COUNTS = {-9: 8, -8: 16, -7: 16, -6: 8, -5: 16}
N_OUTER, N_INNER = 4, 3
SPLIT_COLUMNS = ["split_set", "split_seed", "outer_fold", "pair_id", "log10_concentration", "role", "inner_fold"]
OUTER_TRAIN, OUTER_EVAL = "outer_train", "outer_eval"
SOBOL_BASE2_EXPONENT = 7                     # 2^7 = 128 点
POINT_BOUNDS = (0.01, 1.0)                   # U・U_B の全座標の範囲（対数一様）


def candidate_parameters() -> dict:
    """β・G_v・B_D・B の大きさ・遅延の長さの具体値（確定値、2026-11-23）。"""
    return dict(
        beta_main=np.geomspace(1e-12, 1e5, 35).tolist(),
        beta_d=[1e-8, 1e-6, 1e-4, 1e-2, 1.0],
        g_v=np.geomspace(0.01, 10.0, 9).tolist(),
        two_stage=dict(n_upstream=128, n_voltage=128, n_total=256, density=0.2, spectral_radius=0.9, readout="xV のみ", n_features=128),
        delay=dict(max_lag=399, n_features=400),
    )


# ---------------------------------------------------------------- 候補集合（Sobol）
def sobol_unit(d: int, seed: int, m: int) -> np.ndarray:
    """scrambled Sobol の 2^m 点 (2^m, d)、[0, 1)。先頭の点を除かず、並べ替えない。"""
    return qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(m=m)


def log_uniform(u: np.ndarray, low: float, high: float) -> np.ndarray:
    """u ∈ [0, 1) → 10^(log10 low + u (log10 high − log10 low))。"""
    return 10.0 ** (np.log10(low) + u * (np.log10(high) - np.log10(low)))


def upstream_points(d: int, seed: int, m: int) -> tuple:
    """返り値：u (2^m, d)（Sobol の生の点）、値 (2^m, d)（全座標を POINT_BOUNDS の対数一様に写したもの）。"""
    u = sobol_unit(d, seed, m)
    return u, log_uniform(u, *POINT_BOUNDS)


def check_point_values(values: np.ndarray, names: list) -> None:
    """既存モデルの制約との両立の検査：全て有限・正で、リークの座標（α）は (0, 1]。値は変えず、違反があれば止める。"""
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"点の座標に有限でない値か 0 以下の値がある: {names}")
    leak = [i for i, name in enumerate(names) if name.startswith("alpha")]
    if (values[:, leak] > 1.0).any():
        raise ValueError("リークの座標 α が 1 を超える点がある")


# ---------------------------------------------------------------- ペアの表
def pair_table(recordings_path: str) -> pd.DataFrame:
    """data/recordings.csv の Fig1D・N2 のペア（recording_id の昇順）。波形は読まない。

    検査：濃度ごとの数が EXPECTED_COUNTS（合計 64）、各 recording_id が V の列と Ca の列をそれぞれ 1 つだけ持つ（欠損なし、他のペアと共有しない）。
    """
    table = data.load_recordings(recordings_path)
    pairs = table[(table.panel == "Fig1D") & (table.genotype == "N2")].sort_values("recording_id").reset_index(drop=True)
    counts = {int(c): int(n) for c, n in pairs.log10_concentration.value_counts().items()}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"濃度ごとのペア数が期待と違う: {sorted(counts.items())}（期待 {sorted(EXPECTED_COUNTS.items())}）")
    for side in ("v", "ca"):
        file, column = pairs[f"{side}_file"], pairs[f"{side}_column"]
        if file.isna().any() or column.isna().any():
            raise ValueError(f"{side.upper()} の列が欠けているペアがある")
        if pairs.duplicated([f"{side}_file", f"{side}_column"]).any():
            raise ValueError(f"{side.upper()} の同じ列を複数のペアが共有している")
    return pairs


# ---------------------------------------------------------------- 分割表
def load_splits(path: str) -> pd.DataFrame:
    """分割表を読み、列を確かめる。"""
    splits = pd.read_csv(path)
    if list(splits.columns) != SPLIT_COLUMNS:
        raise ValueError(f"{path}: 列が違う {list(splits.columns)}")
    return splits


def select_split(splits: pd.DataFrame, split_set: int, outer_fold: int) -> pd.DataFrame:
    """(split_set, outer_fold) の 64 行（pair_id の昇順）。外側学習 48（inner_fold が 1〜3 で各 16）と外側評価 16（inner_fold が空）を確かめる。"""
    rows = splits[(splits.split_set == split_set) & (splits.outer_fold == outer_fold)].sort_values("pair_id").reset_index(drop=True)
    train, evaluation = rows[rows.role == OUTER_TRAIN], rows[rows.role == OUTER_EVAL]
    if len(rows) != sum(EXPECTED_COUNTS.values()) or len(train) != 48 or len(evaluation) != 16 or not rows.pair_id.is_unique:
        raise ValueError(f"split_set {split_set}・outer_fold {outer_fold} の行数・役割が期待と違う: {len(rows)}・{len(train)}・{len(evaluation)}")
    if evaluation.inner_fold.notna().any() or sorted(train.inner_fold.value_counts().index) != list(range(1, N_INNER + 1)):
        raise ValueError("inner_fold は外側学習の行だけにあり、1〜3 でなければならない")
    if not (train.inner_fold.value_counts() == 16).all():
        raise ValueError("内側の検証ブロックは 16 ペアずつでなければならない")
    return rows


def inner_assignment(split: pd.DataFrame) -> dict:
    """{k: dict(train=[pair_id], val=[pair_id])}（pair_id の昇順）。T_k = 外側学習のうち内側ブロック k 以外（32）、V_k = ブロック k（16）。"""
    train = split[split.role == OUTER_TRAIN]
    return {k: dict(train=sorted(train[train.inner_fold != k].pair_id), val=sorted(train[train.inner_fold == k].pair_id))
            for k in range(1, N_INNER + 1)}


# ---------------------------------------------------------------- 波形（外側学習の V の列だけ）
def read_voltage(pairs: pd.DataFrame, ids: list, allowed: list, forbidden: list) -> tuple:
    """ids の V の列だけを usecols で読む。ids が allowed の部分集合でなければ、読む前に止まる。forbidden の V の列を 1 つでも含めば止まる。

    返り値：y′ (len(ids), 600) %ΔF/F0（基準補正済み、ids の順）、log10_c (len(ids),)、読んだ列 {file: [列]}。
    """
    outside = sorted(set(ids) - set(allowed))
    if outside:
        raise ValueError(f"外側学習でないペアの列は読まない: {outside[:3]} ほか {len(outside)} 件")
    rows = pairs.set_index("recording_id")
    wanted = rows.loc[ids]
    columns = {path: sorted({int(c) for c in group.v_column}) for path, group in wanted.groupby("v_file")}
    banned = {(row.v_file, int(row.v_column)) for row in rows.loc[forbidden].itertuples()}
    if any((path, c) in banned for path, cols in columns.items() for c in cols):
        raise ValueError("外側評価のペアの V の列を読もうとした")
    frames = {}
    for path, cols in columns.items():
        frame = pd.read_csv(path, header=None, usecols=cols)
        if frame.shape[0] != data.N_FRAMES or not np.isfinite(frame.values).all():
            raise ValueError(f"{path} の列 {cols}：フレーム数 {frame.shape[0]} か非有限値")
        frames[path] = frame
    voltage = np.array([frames[path][int(col)].to_numpy(float) for path, col in zip(wanted.v_file, wanted.v_column)])
    return vm.baseline_correct(data.to_percent(voltage)), wanted.log10_concentration.to_numpy(float), columns


def read_outer_train(pairs: pd.DataFrame, split: pd.DataFrame) -> dict:
    """外側学習 48 ペアの V を読む（select_split の返り値 split を使う）。返り値：ids（昇順）、records (48, 600)、log10_c (48,)、columns（読んだ列）。"""
    ids = sorted(split[split.role == OUTER_TRAIN].pair_id)
    forbidden = sorted(split[split.role == OUTER_EVAL].pair_id)
    records, log10_c, columns = read_voltage(pairs, ids, ids, forbidden)
    return dict(ids=ids, records=records, log10_c=log10_c, columns=columns)


# ---------------------------------------------------------------- 候補集合の読み出し
def load_points(path: str, names: list) -> np.ndarray:
    """upstream_points*.csv の座標 (points, len(names))。浮動小数は丸めずに（round_trip）読む。"""
    table = pd.read_csv(path, float_precision="round_trip")
    if list(table.columns[1:1 + len(names)]) != names or not (table["index"] == np.arange(len(table))).all():
        raise ValueError(f"{path}: 列か index が期待と違う {list(table.columns)}")
    return table[names].to_numpy(float)
