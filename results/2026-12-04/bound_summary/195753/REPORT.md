# 結合モデルの係数の境界への張り付き（記述）

- 入力：Fig1D results/2026-12-03/coupled_evaluation/231132, Fig5AB 案 A results/2026-12-04/fig5_coupled_evaluation/152645, Fig5AB 案 B results/2026-12-04/fig5_coupled_evaluation/153303 の jobs.csv（at_bound 列）。結果：results/2026-12-04/bound_summary/195753。新しい計算はしていない。
- 張り付き = 代表解の座標が範囲の幅の 1 % 以内（単位座標。対数の係数は対数で）。各 group 100 仕事（20 fold × seed 5）。固定した係数は数えない。
- 重み（w・wz）は r 本のどれか 1 本でも張り付いた仕事を数える。

## r = 3 の 5 モデル（どれかのパネルで 10 % 以上の張り付き。値は仕事の割合）

| group | flag | range | Fig1D | Fig5AB 案 A | Fig5AB 案 B |
|---|---|---|---|---|---|
| main_r3 | chi_zm:high | 0〜100 | 0.71 | 0.7 | 0.69 |
| main_r3 | gamma_z:high | 0〜10 | 0.87 | 0.15 | 0.13 |
| main_r3 | gamma_z:low | 0〜10 | 0 | 0.37 | 0.06 |
| main_r3 | kappa_q:high | 1e-3〜10 | 0 | 0.13 | 0.02 |
| main_r3 | m_rest:low | 1e-3〜0.5 | 0.26 | 0.1 | 0 |
| main_r3 | s:low | 0.05 A_T〜2 A_T | 0.23 | 0.29 | 0.2 |
| main_r3 | tau_m:low | 0.05〜10 s | 0.6 | 0.82 | 0.79 |
| main_r3 | tau_v:low | 0.01〜10 s | 0.28 | 0.74 | 0.04 |
| main_r3 | tau_z:low | 0.1〜30 s | 0.28 | 0 | 0 |
| oneway_r3 | chi_zm:high | 0〜100 | 1 | 0.21 | 0.46 |
| oneway_r3 | m_rest:low | 1e-3〜0.5 | 0.05 | 0.82 | 0.65 |
| oneway_r3 | s:low | 0.05 A_T〜2 A_T | 0.31 | 0.45 | 0.34 |
| oneway_r3 | tau_m:low | 0.05〜10 s | 1 | 0.88 | 0.98 |
| kq_zero_r3 | b_c:high | 1e-3〜1e3 | 0 | 0.1 | 0 |
| kq_zero_r3 | chi_zm:high | 0〜100 | 0.8 | 0.2 | 0.58 |
| kq_zero_r3 | gamma_z:high | 0〜10 | 0.21 | 0.02 | 0.03 |
| kq_zero_r3 | gamma_z:low | 0〜10 | 0 | 0.71 | 0 |
| kq_zero_r3 | m_rest:low | 1e-3〜0.5 | 0.78 | 0.85 | 0.46 |
| kq_zero_r3 | s:low | 0.05 A_T〜2 A_T | 0.13 | 0.45 | 0.79 |
| kq_zero_r3 | tau_m:low | 0.05〜10 s | 1 | 0.85 | 0.3 |
| kq_zero_r3 | tau_z:low | 0.1〜30 s | 0 | 0.1 | 0.02 |
| g5_r3 | gamma_n:low | 0〜10 | 0 | 0.26 | 0.02 |
| g5_r3 | kappa_q:high | 1e-3〜10 | 0 | 0.1 | 0 |
| g5_r3 | kappa_q:low | 1e-3〜10 | 0.01 | 0.1 | 0.05 |
| g5_r3 | tau_m:high | 0.05〜10 s | 0 | 0.14 | 0.04 |
| g5_r3 | tau_m:low | 0.05〜10 s | 0.96 | 0.74 | 0.93 |
| g5_r3 | tau_n:high | 0.1〜30 s | 0 | 0.19 | 0.05 |
| g5_r3 | tau_v:low | 0.01〜10 s | 0.88 | 0.35 | 0 |
| g5_r3 | tau_z:low | 0.1〜30 s | 0.04 | 0.25 | 0.07 |
| direct_r3 | chi_zm:high | 0〜100 | 0.59 | 0.73 | 0.64 |
| direct_r3 | chi_zm:low | 0〜100 | 0.03 | 0.22 | 0.02 |
| direct_r3 | gamma_z:low | 0〜10 | 0.07 | 0.69 | 0.59 |
| direct_r3 | kappa_q:high | 1e-3〜10 | 0.74 | 0 | 0 |
| direct_r3 | m_rest:low | 1e-3〜0.5 | 0.02 | 0.02 | 0.53 |
| direct_r3 | s:low | 0.05 A_T〜2 A_T | 0 | 0.25 | 0.22 |
| direct_r3 | tau_m:low | 0.05〜10 s | 0.99 | 0.94 | 0.96 |
| direct_r3 | tau_v:low | 0.01〜10 s | 0.11 | 0.8 | 0.13 |
| direct_r3 | tau_z:low | 0.1〜30 s | 0.08 | 0.16 | 0.01 |

## 収束の割合と張り付いた係数の数の平均

| group | at_bound_mean Fig1D | at_bound_mean Fig5AB 案 A | at_bound_mean Fig5AB 案 B | met_fraction Fig1D | met_fraction Fig5AB 案 A | met_fraction Fig5AB 案 B |
|---|---|---|---|---|---|---|
| direct_r3 | 2.7 | 3.8 | 3.2 | 0.55 | 0.3 | 0.64 |
| g5_r3 | 2.1 | 2.4 | 1.2 | 0.81 | 0.77 | 0.94 |
| kq_zero_r3 | 2.9 | 3.4 | 2.2 | 1 | 0.87 | 1 |
| main_r3 | 3.2 | 3.3 | 2 | 0.78 | 0.73 | 0.68 |
| oneway_r3 | 2.4 | 2.6 | 2.4 | 0.97 | 0.87 | 0.95 |

- 全 group の全係数・全端の数は bound_counts.csv、group ごとの概要（境界の無い仕事の割合を含む）は overview.csv。
- 判定には使わない記述。どの係数を広げるべきかの判断はここでは書かない。
