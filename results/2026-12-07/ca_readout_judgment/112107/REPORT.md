# 段階 3 の判定（Fig1D）

- 計画：docs/ca_readout_state_plan.md 第 4 版。新：results/2026-12-07/ca_readout_state/111549、main：results/2026-12-03/coupled_evaluation/231132。結果フォルダ：results/2026-12-07/ca_readout_judgment/112107。
- 判定の fold は split_set [2, 3, 4, 5]。数値は条件ごとの表と CSV。解釈はこのファイルには書かない（統合の文書で行う）。

## 分類（5.3 節）と終了の条件（6 節）

| panel | classification | time | j_ca | j_v | peak | j | n_judged_jobs | met_new | met_main | nonconverged | tau_c_bound | boundary_concentration | nest_broken | nest_broken_half | gate_new | gate_main |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fig1D | 一貫した改善を確認できず | 満たさない | 保留 | 保留 | 保留 | 保留 | 80 | 59 | 62 | False | 31 | False | 9 | False | True | True |

## 波形の誤差（5.2 節。ΔX = 新 − main、fold の値は seed の平均。label は 10⁻⁹ の関門のあと）

| quantity | label | label_ungated | delta_med | delta_p | wins | losses | without_broken | met_both_only |
|---|---|---|---|---|---|---|---|---|
| J_Ca | 保留 | 保留 | -0.009928 | 0.02046 | 10 | 6 | 保留 | 保留 |
| J_V | 保留 | 保留 | -0.004757 | 0.0209 | 11 | 5 | 保留 | 区別できない |
| peak | 保留 | 保留 | -0.08872 | 0.628 | 11 | 5 | 保留 | 保留 |
| J | 保留 | 保留 | -0.01614 | 0.05329 | 10 | 6 | 保留 | 保留 |

## 時間の条件（5.1 節、案 1。fold の値は seed の中央値。without_broken・met_both_only は併記で判定に使わない）

| n_usable_folds | n_excluded_cells | delta_p_t | both | new_missing | main_missing | both_missing | obs_missing | label | x_median | wins | losses | set_neg | set_pos | c | late_to_early | early_to_late | e50_new_median | e50_main_median | without_broken | met_both_only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 0 | 0.05294 | 80 | 0 | 0 | 0 | 0 | 保留 | -0.01878 | 14 | 2 | 4 | 0 | -8 | 1 | 0 | 0.8392 | 0.8765 | 保留 | 保留 |
| 16 | 0 | 0.1441 | 80 | 0 | 0 | 0 | 0 | 保留 | -0.007273 | 15 | 1 | 4 | 0 | -6 | 0 | 0 | 0.3287 | 0.4602 | 保留 | 保留 |
| 16 | 0 | 0.2274 | 80 | 0 | 0 | 0 | 0 | 保留 | -0.008585 | 11 | 5 | 4 | 0 | -5 | 5 | 0 | 0.4117 | 0.448 | 保留 | 区別できない |

- late_to_early：e₅₀(main) > 0 かつ e₅₀(新) < 0 のセル（遅すぎ → 早すぎ）、early_to_late はその逆。判定の fold だけ。セルごとの値は time_cells.csv。

## 計画からの逸脱（未出力、2026-12-07 に記録）

- 計画 第 4 版 5.1 節 7 で併記するとした次の 2 つを、判定スクリプトが出力していない。どちらも判定には使わない量で、分類には影響しない。
  - 窓の端に山がある件数
  - 平滑化 σ 0.1・0.25 s の版の x̄ の中央値（参考）
- 利用者の判断（2026-12-07）：スクリプトの修正・再実行で後から足すことはせず、逸脱として記録して段階 3 を閉じる。
