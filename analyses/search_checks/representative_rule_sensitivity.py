"""代表解の規則の感度：本評価を同じ設定で当てはめ直し、代表解だけを best_loss にする（docs/coupled/representative_rule_sensitivity_plan.md 第 3 版、2026-12-09）。

best_loss = 第 2 段の開始点ごとの最後の終点のうち、有効（損失が有限）なものの中で学習損失が最小のもの。met（q_opt ≤ 1e-6）は見ない。
本評価の best_met（cps.representative）からの、結果を見たあとの変更なので逸脱として記録する。元の判定は差し替えない。

やり方：cu.representative_endpoint を best_loss に置き換えてから、coupled_evaluation.main / fig5_coupled_evaluation.main をそのまま呼ぶ。
  main・oneway・kq_zero（coupled_update）、g5（coupled_voltage_brake）、direct（coupled_direct）はどれも cu.representative_endpoint を通る。
  tandem・filter は開始点を持たないので変わらない。仕事は multiprocessing の fork で子に渡るので、置き換えは子にも効く（fork でなければ止める）。
再現の確認：当てはめ直しの開始点ごとの損失（start_losses）を元の jobs.csv と照合する。tandem・filter は j_v・j_ca を照合する（fit_loss は無い）。新の代表解の損失が開始点の最良と一致することも確かめる。
  相対差が 1e-9 を超えた仕事が 1 つでもあれば止める（結果フォルダは残り、README の状態は「失敗」になる）。
結果：results/<日付>/representative_rule_sensitivity/<時刻>/（本評価と同じ形 ＋ reproduction.csv）。

使い方（リポジトリの直下で。引数の 2 つ目以降は元のスクリプトにそのまま渡す）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.search_checks.representative_rule_sensitivity fig1d configs/coupled_evaluation.json results/2026-12-03/coupled_search/121543 --processes 18
    python -m analyses.search_checks.representative_rule_sensitivity fig5_a configs/fig5_coupled_evaluation.json results/2026-12-03/coupled_search/121543 --case A --processes 18
    python -m analyses.search_checks.representative_rule_sensitivity fig5_b configs/fig5_coupled_evaluation.json results/2026-12-04/fig5_coupled_search/141606 --case B --processes 18
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import contextlib
import json
import multiprocessing
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import evaluation as coupled_evaluation
from analyses.coupled_fig5 import evaluation as fig5_coupled_evaluation
from awa_vca.coupled import update as cu
from awa_vca.check_folder import run_folder

RUN_NAME = "representative_rule_sensitivity"
TOLERANCE = 1e-9
RUNS = {
    "fig1d": dict(module=coupled_evaluation, original="results/2026-12-03/coupled_evaluation/231132", label="Fig1D"),
    "fig5_a": dict(module=fig5_coupled_evaluation, original="results/2026-12-04/fig5_coupled_evaluation/152645", label="Fig5AB 案 A"),
    "fig5_b": dict(module=fig5_coupled_evaluation, original="results/2026-12-04/fig5_coupled_evaluation/153303", label="Fig5AB 案 B"),
}
KEYS = ["group", "split_set", "outer_fold", "seed"]


def best_loss_endpoint(fitted: dict) -> dict:
    """第 2 段の開始点ごとの最後の終点のうち、有効なものの中で損失最小（同値なら先のもの）。cu.representative_endpoint と同じ形の dict を返す。"""
    ends = cu.last_endpoints(fitted["second"])
    valid = [i for i, end in enumerate(ends) if end["valid"]]
    if not valid:
        raise ValueError("有効な終点が無い")
    best = ends[valid[int(np.argmin([ends[i]["loss"] for i in valid]))]]
    return dict(best, n_met=sum(e["met"] for e in ends), n_valid=len(valid), n_starts=len(ends))


def relative_difference(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """|new − old| / max(|old|, 1e-300)。"""
    return np.abs(new - old) / np.maximum(np.abs(old), 1e-300)


def reproduction_table(new_jobs: pd.DataFrame, old_jobs: pd.DataFrame) -> pd.DataFrame:
    """仕事ごとの照合：開始点を持つモデルは start_losses の最大相対差、持たないモデルは j_v・j_ca の最大相対差。非有限があれば止める。"""
    old = old_jobs.set_index(KEYS).loc[new_jobs.set_index(KEYS).index]
    rows = []
    for (key, new), (_, before) in zip(new_jobs.set_index(KEYS).iterrows(), old.iterrows()):
        if isinstance(new.start_losses, str):
            a, b = np.array(json.loads(new.start_losses)), np.array(json.loads(before.start_losses))
            if a.shape != b.shape:
                raise ValueError(f"開始点の数が元と違う: {key}")
            if relative_difference(np.array(new.fit_loss), np.array(np.nanmin(a))) > TOLERANCE:
                raise ValueError(f"代表解が開始点の最良でない（best_loss の置き換えが効いていない）: {key}")
            checked = "start_losses"
        else:
            a, b = new[["j_v", "j_ca"]].to_numpy(float), before[["j_v", "j_ca"]].to_numpy(float)
            checked = "j_v j_ca"
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"照合する値に非有限がある: {key}")
        rows.append(dict(zip(KEYS, key), checked=checked, max_relative_difference=float(relative_difference(a, b).max()),
                         old_fit_loss=before.fit_loss, new_fit_loss=new.fit_loss, old_met=before.met, new_met=new.met))
    return pd.DataFrame(rows)


def main(argv: list) -> int:
    if len(argv) < 2 or argv[1] not in RUNS:
        raise SystemExit(f"1 つ目の引数は {sorted(RUNS)} のどれか")
    if multiprocessing.get_start_method() != "fork":
        raise RuntimeError("fork でないと、代表解の置き換えが子のプロセスに効かない")
    spec = RUNS[argv[1]]
    cu.representative_endpoint = best_loss_endpoint
    folders = []

    @contextlib.contextmanager
    def renamed_run_folder(name: str, purpose: str):
        with run_folder(RUN_NAME, f"代表解の規則の感度（best_loss、{spec['label']}、元 {spec['original']}）：{purpose}") as out:
            folders.append(out)
            yield out
            check_reproduction(out, spec["original"])

    spec["module"].run_folder = renamed_run_folder
    return spec["module"].main([spec["module"].__file__] + argv[2:])


def check_reproduction(out: str, original: str) -> None:
    """当てはめ直しが元の本評価を再現したか。表を保存し、許容を超えた仕事があれば止める。"""
    table = reproduction_table(pd.read_csv(os.path.join(out, "jobs.csv")), pd.read_csv(os.path.join(original, "jobs.csv")))
    table.to_csv(os.path.join(out, "reproduction.csv"), index=False)
    bad = table[table.max_relative_difference > TOLERANCE]
    print(f"再現の確認：{len(table)} 仕事、最大相対差 {table.max_relative_difference.max():.3g}、許容 {TOLERANCE:g} 超 {len(bad)}", flush=True)
    if len(bad):
        raise ValueError(f"元の本評価を再現しない仕事が {len(bad)} 個（reproduction.csv）")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
