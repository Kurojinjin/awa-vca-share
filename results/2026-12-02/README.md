# 2026-12-02 の実行結果

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 05:44:27 | [pc_readout_reconstruction/](pc_readout_reconstruction/)（最後の実行 054427） | リザバーの上位の主成分の読み出しで V・Ca の濃度別平均を再現（20 fold、リッジ） | 完了 |
| 14:06:23 | [low_concentration_check/](low_concentration_check/)（最後の実行 140623） | 10⁻⁹ の分母・雑音と Ca の基線の下がり（褪色）の記述 | 完了 |
| 14:26:23 | [concentration_weight_check/](concentration_weight_check/)（最後の実行 142623） | 4 濃度の J の重み n_c/σ_c² の fold 間の揺れと 10⁻⁹ の基準の候補 | 完了 |
| 14:30:54 | [noise_floor_check/](noise_floor_check/)（最後の実行 143054） | 主の採点（1/d²、4 濃度）での雑音の床と学習平均・0 の得点（fold・組ごと） | 完了 |
| 20:28:13 | [beta_scale_check/](beta_scale_check/)（最後の実行 202813） | 主成分を RMS でそろえたときにリッジが選ぶ β の範囲（split_set 1 の外側学習の内側 3 fold） | 完了 |
| 23:58:30 | [coupled_stage0_timing/](coupled_stage0_timing/)（最後の実行 235830） | 結合モデルの第 0 段：時間の測定（開始点 4、max_nfev 400） | 完了 |
