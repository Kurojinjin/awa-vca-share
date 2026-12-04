"""結合モデルの本評価で、係数が範囲のどちらの端にどれだけ張り付いたかの一覧（記述。⑥ 境界の方針を決める材料、2026-12-04 利用者の依頼）。

新しい計算はしない。本評価の jobs.csv の at_bound 列（coupled_search.fit_info。代表解の座標が範囲の幅の 1 % 以内にある自由な係数、「名前:low/high」）を数える。
対象：Fig1D 231132（全 group）、Fig5AB 案 A 152645・案 B 153303（r = 3 の 5 group）。各 group 100 仕事（20 fold × seed 5）。固定した係数（一方向の κ_q・γ_z など）は数えない。

使い方（リポジトリの直下で）：
    python bound_summary.py
"""
import json
import os
import sys

import pandas as pd

from awa_vca import data
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder

RUN_NAME = "bound_summary"
RUNS = {"Fig1D": "results/2026-12-03/coupled_evaluation/231132",
        "Fig5AB 案 A": "results/2026-12-04/fig5_coupled_evaluation/152645",
        "Fig5AB 案 B": "results/2026-12-04/fig5_coupled_evaluation/153303"}
PRIMARY = ["main_r3", "oneway_r3", "kq_zero_r3", "g5_r3", "direct_r3"]
# 範囲（awa_vca/coupled_update.make_region・coupled_voltage_brake.make_region・coupled_direct.make_region）。A_T = 学習側の V の濃度平均の窓の最大。
RANGES = {"tau_v": "0.01〜10 s", "tau_m": "0.05〜10 s", "s": "0.05 A_T〜2 A_T", "m_rest": "1e-3〜0.5", "kappa_q": "1e-3〜10", "tau_z": "0.1〜30 s",
          "gamma_z": "0〜10", "chi_zm": "0〜100", "b_c": "1e-3〜1e3", "tau_n": "0.1〜30 s", "gamma_n": "0〜10", "chi_n": "0〜100", "w": "±10 A_T", "wz": "±10 A_T"}


def family(name: str) -> str:
    """w1・wz2 などの読み出しの重みを w・wz にまとめる。"""
    for prefix in ("wz", "w"):
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return prefix
    return name


def flag_counts(jobs: pd.DataFrame) -> pd.DataFrame:
    """group × 係数 × 端 → 張り付いた仕事の割合（重みは r 本のどれか 1 本でも張り付いた仕事を数える）。"""
    rows = []
    for group, g in jobs.groupby("group"):
        if g.at_bound.isna().all() and g.n_at_bound.isna().all():
            continue                                                       # 最適化をしない group（tandem・filter）
        flags = g.at_bound.fillna("").str.split()
        pairs = flags.apply(lambda f: sorted({(family(x.split(":")[0]), x.split(":")[1]) for x in f}))
        for (name, side), n in pd.Series([p for ps in pairs for p in ps], dtype=object).value_counts().items():
            rows.append(dict(group=group, coefficient=name, side=side, n_jobs=int(n), fraction=n / len(g), range=RANGES[name]))
    return pd.DataFrame(rows)


def overview(jobs: pd.DataFrame) -> pd.DataFrame:
    """group ごとの仕事の数、収束の割合、張り付いた係数の数の平均、境界が無い仕事の割合。"""
    g = jobs[jobs.n_at_bound.notna()].groupby("group")
    return pd.DataFrame(dict(n_jobs=g.size(), met_fraction=g.met.mean(), at_bound_mean=g.n_at_bound.mean(),
                             no_bound_fraction=g.n_at_bound.apply(lambda x: (x == 0).mean()))).reset_index()


def wide(counts: pd.DataFrame, panels: list) -> pd.DataFrame:
    """r = 3 の group × 「係数:端」の行、パネルを列にした割合の表（どれかのパネルで 10 % 以上のものだけ）。"""
    c = counts[counts.group.isin(PRIMARY)].assign(flag=lambda d: d.coefficient + ":" + d.side)
    table = c.pivot_table(index=["group", "flag", "range"], columns="panel", values="fraction", aggfunc="first").fillna(0.0)[panels].reset_index()
    table = table[table[panels].max(axis=1) >= 0.10]
    table["group"] = pd.Categorical(table.group, PRIMARY)
    return table.sort_values(["group", "flag"]).reset_index(drop=True)


def main() -> int:
    with run_folder(RUN_NAME, "結合モデルの本評価の係数の境界への張り付きの一覧（Fig1D 231132、Fig5AB 152645・153303）") as out:
        counts, views = [], []
        for panel, folder in RUNS.items():
            jobs = pd.read_csv(os.path.join(folder, "jobs.csv"))
            counts.append(flag_counts(jobs).assign(panel=panel))
            views.append(overview(jobs).assign(panel=panel))
        counts, views = pd.concat(counts, ignore_index=True), pd.concat(views, ignore_index=True)
        counts.to_csv(os.path.join(out, "bound_counts.csv"), index=False)
        views.to_csv(os.path.join(out, "overview.csv"), index=False)
        table = wide(counts, list(RUNS))
        table.to_csv(os.path.join(out, "bound_table_r3.csv"), index=False)
        primary_views = views[views.group.isin(PRIMARY)].pivot_table(index="group", columns="panel", values=["met_fraction", "at_bound_mean"]).round(2)
        primary_views.columns = [f"{a} {b}" for a, b in primary_views.columns]
        sha256 = {f"{folder}/jobs.csv": data.file_sha256(os.path.join(folder, "jobs.csv")) for folder in RUNS.values()}
        sha256["bound_summary.py"] = data.file_sha256("bound_summary.py")
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(runs=RUNS, tolerance="範囲の幅の 1 %（単位座標、対数の係数は対数で）", sha256=sha256), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n".join([
                "# 結合モデルの係数の境界への張り付き（記述）", "",
                f"- 入力：{', '.join(f'{k} {v}' for k, v in RUNS.items())} の jobs.csv（at_bound 列）。結果：{out}。新しい計算はしていない。",
                "- 張り付き = 代表解の座標が範囲の幅の 1 % 以内（単位座標。対数の係数は対数で）。各 group 100 仕事（20 fold × seed 5）。固定した係数は数えない。",
                "- 重み（w・wz）は r 本のどれか 1 本でも張り付いた仕事を数える。", "",
                "## r = 3 の 5 モデル（どれかのパネルで 10 % 以上の張り付き。値は仕事の割合）", "",
                markdown_table(table, 2), "",
                "## 収束の割合と張り付いた係数の数の平均", "",
                markdown_table(primary_views.reset_index(), 2), "",
                "- 全 group の全係数・全端の数は bound_counts.csv、group ごとの概要（境界の無い仕事の割合を含む）は overview.csv。",
                "- 判定には使わない記述。どの係数を広げるべきかの判断はここでは書かない。", ""]))
        print(markdown_table(table, 2))
        print(markdown_table(primary_views.reset_index(), 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
