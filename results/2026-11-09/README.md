# 2026-11-09 の実行結果

## 同じ検証の組（移行前の形の索引。2026-11-17 に追記）

同じ名前の実行が複数ある検証。どれを使うかは、下の「実行の一覧」の状態の注記で確かめる（注記が無い組は、時刻の最も遅いものが最後の実行）。

| 検証 | 実行の数 | 実行フォルダ（時刻順） |
|---|---|---|
| search_method_smoke | 3 | [210707](210707_search_method_smoke/)、[210840](210840_search_method_smoke/)、[211018](211018_search_method_smoke/) |
| structure_compare_smoke | 2 | [212502](212502_structure_compare_smoke/)、[212545](212545_structure_compare_smoke/) |
| peak_representation | 2 | [221705](221705_peak_representation/)、[221744](221744_peak_representation/) |

## 実行の一覧

下の表の最初の 5 件は、旧形式 `results/20261109-HHMMSS_<名前>/` で保存したものを、2026-11-09 19:58 にここへ移した。
フォルダの中身は書き換えていないので、中の REPORT.md・CSV には旧パスがそのまま残っている。
旧 `results/20261109-HHMMSS_<名前>/` は、新 `results/2026-11-09/HHMMSS_<名前>/` と読み替える。

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 17:56:03 | [175603_pilot](175603_pilot/) | B1 の学習・評価（configs/pilot.json） | 完了 |
| 17:56:14 | [175614_search_selected](175614_search_selected/) | B1 の学習・評価（configs/search_selected.json） | 完了 |
| 18:13:10 | [181310_b1_inspection](181310_b1_inspection/) | 保存済みの B1（pilot・search_selected）の係数と再現波形の確認（学習しない） | 削除（利用者の指示、2026-12-03。修論で使わない系列（①・②）の図。元の状態：完了） |
| 18:23:29 | [182329_b1_loss_breakdown](182329_b1_loss_breakdown/) | 保存済みの B1 の train の損失を濃度・局面に分解（学習しない） | 完了 |
| 19:32:38 | [193238_optimization_audit_checks](193238_optimization_audit_checks/) | 最適化手順の仕様監査のための検算（学習・探索しない） | 完了 |
| 20:11:12 | [201112_ca_local_diagnostics](201112_ca_local_diagnostics/) | 採用解の Ca 係数の局所数値診断（train のみ、最適化なし） | 完了 |
| 20:18:53 | [201853_ca_aggregated_check](201853_ca_aggregated_check/) | 集約残差 √n_c(予測 − 条件平均) での照合と 1 回の最適化（train のみ） | 完了 |
| 20:19:50 | [201950_gradient_identity_check](201950_gradient_identity_check/) | 勾配の対応 J_aggᵀr_agg = Jᵀr の補足検算（同じ dŷ を使う、最適化なし） | 完了 |
| 21:03:34 | [210334_bo_implementation_check](210334_bo_implementation_check/) | BO の探索ループの実装確認（Hartmann 恒等変換・正の関数で対数変換） | 完了 |
| 21:07:07 | [210707_search_method_smoke](210707_search_method_smoke/) | 探索方法の比較 Sobol 継続 対 BO（反復 [0, 1]、予算 24） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 21:08:40 | [210840_search_method_smoke](210840_search_method_smoke/) | 探索方法の比較 Sobol 継続 対 BO（反復 [0, 1]、予算 24） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 21:10:18 | [211018_search_method_smoke](211018_search_method_smoke/) | 探索方法の比較 Sobol 継続 対 BO（反復 [0, 1]、予算 24） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 21:25:02 | [212502_structure_compare_smoke](212502_structure_compare_smoke/) | 基本構造の比較（探索 [1]、予算 8） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：失敗） |
| 21:25:45 | [212545_structure_compare_smoke](212545_structure_compare_smoke/) | 基本構造の比較（探索 [1]、予算 8） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 21:30:06 | [213006_structure_compare_pretest](213006_structure_compare_pretest/) | 構造比較の本実行前：tests/test_structures.py の合格と実行コードの hash | 完了 |
| 21:30:15 | [213015_structure_compare](213015_structure_compare/) | 基本構造の比較（探索 [1, 2, 3]、予算 128） | 完了 |
| 21:59:52 | [215952_structure_waveforms](215952_structure_waveforms/) | 構造比較の再現波形（外した濃度の予測、fresh seed、h*・β* 固定） | 削除（利用者の指示、2026-12-03。修論で使わない系列（①・②）の図。元の状態：完了） |
| 22:04:38 | [220438_peak_description](220438_peak_description/) | train 4 濃度の V の刺激直後の山の記述（10⁻⁶ の山が再現されない理由の材料、学習なし） | 完了 |
| 22:17:05 | [221705_peak_representation](221705_peak_representation/) | 10⁻⁶ の山についての固定状態での表現の診断 A〜C（読み出しだけ解き直す） | 削除（利用者の指示、2026-12-03。途中の版。元の状態：完了） |
| 22:17:44 | [221744_peak_representation](221744_peak_representation/) | 10⁻⁶ の山についての固定状態での表現の診断 A〜C（読み出しだけ解き直す） | 完了 |
| 22:38:31 | [223831_ca_structure_smoke](223831_ca_structure_smoke/) | 共通の現行 Ca 変換を付けた構造比較（['T100', 'S200']、探索 [1]、seed 添字 [0, 1]） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 22:52:59 | [225259_ca_structure_pretest](225259_ca_structure_pretest/) | Ca 構造比較の本実行前：短い確認との hash の一致、単体テスト | 完了 |
| 22:53:09 | [225309_ca_structure_compare](225309_ca_structure_compare/) | 共通の現行 Ca 変換を付けた構造比較（['T100', 'S100', 'S200', 'T100-both', 'T100-tied']、探索 [1, 2, 3]、seed 添字 [0, 1, 2, 3, 4]） | 完了 |
