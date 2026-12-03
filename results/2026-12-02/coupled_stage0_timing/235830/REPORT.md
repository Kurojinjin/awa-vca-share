# 結合モデルの第 0 段：時間の測定

- 位置づけ：結合モデルの第 0 段（時間の測定。docs/coupled_evaluation_plan.md 2 節）。主のモデル（docs/coupled_update_spec.md A.3）を r = 20 で、split_set 1・outer fold 1 の外側学習 48 だけに当てはめる。外側評価は読まない。探索的な時間の測定で、判定には使わない。
- 結果フォルダ：results/2026-12-02/coupled_stage0_timing/235830。設定：configs/coupled_stage0_timing.json（sha256 `9397fdcb79e88bf6c0d54a12cbe0ce5e10740121c792ce870ac43c99f0646b3c`）、引数：開始点 4、max_nfev 400、smoke False。
- 対象：split_set 1・outer fold 1 の外側学習 48 記録（4 濃度 42 記録を使用）。外側評価は読んでいない。
- リザバー：N = 128、α = 0.1、input_scale = 0.1、density = 0.2、spectral_radius = 0.9、行列 seed 20261201。主成分 r = 20（刺激だけの RMS でそろえた）。
- 固定値：ρ = -0.0840564 /s（外側学習の全記録の刺激前の傾きの中央値）、E = 5.37044（2.0 × 学習側の 4 濃度の V′ の濃度平均の窓の最大）、A_T = 2.68522、β = 0.0001、τ_K = 0.4 s。
- 当てはめ：trf、[0, 1] の箱、Sobol 4 開始点（seed 20261201）、max_nfev 400、継続 1 回。w の初期座標はリッジ解（全開始点で同じ。座標の範囲 0.4943〜0.5023）。第 1 段は γ_z = χ_zm = 0（27 係数）、第 2 段は全 29 係数。
- コード：coupled_stage0_timing.py, awa_vca/coupled_update.py（sha256 は config.json）。BLAS は 1 スレッド。
- リザバーの状態は single_reservoir で作った（pc_readout_reconstruction.reservoir_states は density・spectral_radius を内部の値に固定するため。値は同じ 0.2・0.9）。

## 時間

- 入力の読み込み 0.08 s、リザバーと主成分 0.14 s、w のリッジ 0.002 s、当てはめの全体 12.41 s。

| fit_stage | n_free | wall_seconds | evaluations | nonfinite_evaluations | seconds_per_evaluation | seconds_per_start | n_endpoints | nfev_total |
|---|---|---|---|---|---|---|---|---|
| 1 | 27 | 5.7 | 14637 | 0 | 0.00039 | 1.43 | 8 | 1025 |
| 2 | 29 | 6.71 | 16844 | 0 | 0.000398 | 1.68 | 8 | 1760 |

## 終点（fit_stage 1 = 第 1 段、2 = 第 2 段。stage = first / continued）

| start | fit_stage | stage | status | nfev | seconds | loss | q_opt | met | valid | solver_warnings | n_at_bound | at_bound |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | first | 2 | 43 | 0.746 | 0.288 | 0.00124 | False | True | 0 | 2 | tau_m:low s:low |
| 0 | 1 | continued | 1 | 22 | 0.346 | 0.288 | 9.56e-07 | True | True | 0 | 2 | tau_m:low s:low |
| 1 | 1 | first | 2 | 43 | 0.764 | 0.31 | 0.000306 | False | True | 0 | 3 | s:low kappa_q:low tau_z:low |
| 1 | 1 | continued | 1 | 16 | 0.249 | 0.31 | 5.61e-07 | True | True | 0 | 3 | s:low kappa_q:low tau_z:low |
| 2 | 1 | first | 2 | 58 | 1.06 | 0.288 | 0.000879 | False | True | 0 | 2 | tau_m:low s:low |
| 2 | 1 | continued | 0 | 400 | 0.897 | 0.288 | 2.5e-06 | False | True | 611 | 2 | tau_m:low s:low |
| 3 | 1 | first | 2 | 43 | 0.709 | 0.288 | 0.0017 | False | True | 0 | 2 | tau_m:low s:low |
| 3 | 1 | continued | 0 | 400 | 0.723 | 0.288 | 1.55e-05 | False | True | 667 | 2 | tau_m:low s:low |
| 0 | 2 | first | 2 | 33 | 0.667 | 0.238 | 0.00161 | False | True | 0 | 3 | tau_m:low m_rest:low chi_zm:high |
| 0 | 2 | continued | 0 | 400 | 0.956 | 0.238 | 7.74e-06 | False | True | 621 | 3 | tau_m:low m_rest:low chi_zm:high |
| 1 | 2 | first | 2 | 64 | 1.2 | 0.262 | 7.61e-05 | False | True | 0 | 6 | s:low m_rest:low kappa_q:high tau_z:low gamma_z:low chi_zm:high |
| 1 | 2 | continued | 0 | 400 | 0.586 | 0.262 | 1.51e-06 | False | True | 683 | 6 | s:low m_rest:low kappa_q:high tau_z:low gamma_z:low chi_zm:high |
| 2 | 2 | first | 2 | 32 | 0.644 | 0.238 | 0.000479 | False | True | 0 | 3 | tau_m:low m_rest:low chi_zm:high |
| 2 | 2 | continued | 0 | 400 | 0.962 | 0.238 | 2.19e-05 | False | True | 619 | 3 | tau_m:low m_rest:low chi_zm:high |
| 3 | 2 | first | 2 | 31 | 0.632 | 0.238 | 0.00221 | False | True | 0 | 3 | tau_m:low m_rest:low chi_zm:high |
| 3 | 2 | continued | 0 | 400 | 1.05 | 0.238 | 2.25e-05 | False | True | 597 | 3 | tau_m:low m_rest:low chi_zm:high |

- 座標 u（全係数）は endpoints.csv。損失 = ‖f‖²（J_V + J_Ca + β‖w‖²）。status −2 は開始点で残差が非有限（当てはめを始めていない）。
