# 2026-11-11 の実行結果

## 同じ検証の組（移行前の形の索引。2026-11-17 に追記）

同じ名前の実行が複数ある検証。どれを使うかは、下の「実行の一覧」の状態の注記で確かめる（注記が無い組は、時刻の最も遅いものが最後の実行）。

| 検証 | 実行の数 | 実行フォルダ（時刻順） |
|---|---|---|
| state_diagnostics_smoke | 2 | [141656](141656_state_diagnostics_smoke/)、[141818](141818_state_diagnostics_smoke/) |
| solver_accuracy_smoke | 5 | [141704](141704_solver_accuracy_smoke/)、[141826](141826_solver_accuracy_smoke/)、[141931](141931_solver_accuracy_smoke/)、[142022](142022_solver_accuracy_smoke/)、[142713](142713_solver_accuracy_smoke/) |
| range_budget_smoke | 2 | [152107](152107_range_budget_smoke/)、[152617](152617_range_budget_smoke/) |

## 実行の一覧

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 00:02:43 | [000243_fig5_n2_describe](000243_fig5_n2_describe/) | Fig1D と Fig5AB の N2 の濃度別の記述とパネルの比の bootstrap 区間（モデルなし） | 完了 |
| 00:03:01 | [000301_fig5_n2_transfer](000301_fig5_n2_transfer/) | Fig1D で学習した無調整の予測と Fig5AB の N2 の平均波形の比較（保存済みの予測を読む。V̂ は作り直す） | 完了 |
| 01:02:57 | [010257_fig5_gain_smoke](010257_fig5_gain_smoke/) | Fig5AB へのパネル共通の観測ゲインの較正（T100 探索 [1]、seed 添字 [0]、B1 True） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 01:29:52 | [012952_fig5_gain_calibration](012952_fig5_gain_calibration/) | Fig5AB へのパネル共通の観測ゲインの較正（T100 探索 [1, 2, 3]、seed 添字 [0, 1, 2, 3, 4]、B1 True） | 完了 |
| 02:30:52 | [023052_thesis_structure](023052_thesis_structure/) | 修論全体の構成整理（既存の計画・結果・REPORT・handoff の統合。新しい解析なし） | 完了 |
| 03:47:03 | [034703_tpe_env_setup](034703_tpe_env_setup/) | 複製環境 awa_vca_tpe の構築と optuna 4.3.0 の導入の記録（既存環境は変えない） | 完了 |
| 04:12:32 | [041232_structure_search_smoke](041232_structure_search_smoke/) | 128 ノード基準の構造・探索の探索（系列 ['AB', 'C']、構造 ['T128', 'S128']、反復 [1]、fold [1]、n_init 8） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 04:14:50 | [041450_structure_search_smoke_resume](041450_structure_search_smoke_resume/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（短い確認。--prepare で作り、状態は手で更新）） |
| 04:15:45 | [041545_structure_search_timing](041545_structure_search_timing/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['T128']、反復 [1]、fold [1]、n_init 128） | 完了 |
| 04:17:32 | [041732_structure_search_parallel_check](041732_structure_search_parallel_check/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（短い確認。--prepare で作り、状態は手で更新） |
| 04:36:12 | [043612_structure_search_resume_check_ref](043612_structure_search_resume_check_ref/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（停止・再開の確認の基準。系列 AB、T128、反復 1、fold 2、n_init 8、予算 16・24 だけを実行。説明欄は --prepare の既定の全体で、実行した範囲ではない。状態は手で更新） |
| 04:36:39 | [043639_structure_search_resume_check_TERM3](043639_structure_search_resume_check_TERM3/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（TERM 3 s で停止→再開。修正前のコード。照合は 132616） |
| 04:37:09 | [043709_structure_search_resume_check_KILL6](043709_structure_search_resume_check_KILL6/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（KILL 6 s で停止。修正前のコードの再開は journal のロックが残って 8 時間以上回り続けたので、手で止めた。修正後のコードで再開して完了。照合は 132616） |
| 13:21:07 | [132107_structure_search_resume_check_TERM9](132107_structure_search_resume_check_TERM9/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（TERM 9 s で停止→再開。修正前のコード。照合は 132616） |
| 13:21:37 | [132137_structure_search_double_start_check](132137_structure_search_double_start_check/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（二重起動。修正前のコード。照合は 132616） |
| 13:23:53 | [132353_structure_search_resume_recheck_KILL4](132353_structure_search_resume_recheck_KILL4/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（KILL 4 s で停止→再開。修正後のコード。照合は 132616） |
| 13:24:21 | [132421_structure_search_resume_recheck_KILL8](132421_structure_search_resume_recheck_KILL8/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（KILL 8 s で停止→再開。修正後のコード。照合は 132616） |
| 13:24:50 | [132450_structure_search_resume_recheck_TERM9](132450_structure_search_resume_recheck_TERM9/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（TERM 9 s で停止→再開。修正後のコード。照合は 132616） |
| 13:25:18 | [132518_structure_search_double_start_recheck](132518_structure_search_double_start_recheck/) | 128 ノード基準の構造・探索の探索（系列 ['AB']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 8） | 完了（二重起動。修正後のコード。2 つ目は lock の ValueError で何も書かずに止まった。照合は 132616） |
| 13:26:16 | [132616_resume_check_compare](132616_resume_check_compare/) | 128 ノード基準の探索の停止・再開・二重起動の短い確認の照合（内側の J のみ、外側 held なし） | 完了 |
| 14:06:03 | [140603_verified_code_snapshot](140603_verified_code_snapshot/) | 改訂計画の実装の前の、検証済みのコード・文書の保存（停止・再開の修正を含む版。git は使わない） | 完了 |
| 14:16:56 | [141656_state_diagnostics_smoke](141656_state_diagnostics_smoke/) | 128 ノードの状態診断と β の格子の候補（観測を使わない。点 × seed 90、limit 6） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（小規模の確認。critic 対応の前半の版）） |
| 14:17:04 | [141704_solver_accuracy_smoke](141704_solver_accuracy_smoke/) | 読み出しの解き方（solve・eig・svd）の精度の比較（β 48 点、ケース 14、格子 141656_state_diagnostics_smoke） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（小規模の確認。旧版：solve の失敗の扱い・β ごとの表なし）） |
| 14:18:18 | [141818_state_diagnostics_smoke](141818_state_diagnostics_smoke/) | 128 ノードの状態診断と β の格子の候補（観測を使わない。点 × seed 90、limit 6） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（小規模の確認。今の版）） |
| 14:18:26 | [141826_solver_accuracy_smoke](141826_solver_accuracy_smoke/) | 読み出しの解き方（solve・eig・svd）の精度の比較（β 48 点、ケース 14、格子 141818_state_diagnostics_smoke） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（小規模の確認。旧版：高精度の基準は「小さい状態」だけ）） |
| 14:19:31 | [141931_solver_accuracy_smoke](141931_solver_accuracy_smoke/) | 読み出しの解き方（solve・eig・svd）の精度の比較（β 48 点、ケース 14、格子 141818_state_diagnostics_smoke） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（小規模の確認。修正の適用に失敗したまま走らせた旧版。141826 と同じ内容）） |
| 14:20:22 | [142022_solver_accuracy_smoke](142022_solver_accuracy_smoke/) | 読み出しの解き方（solve・eig・svd）の精度の比較（β 48 点、ケース 14、格子 141818_state_diagnostics_smoke） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（小規模の確認。今の版）） |
| 14:27:13 | [142713_solver_accuracy_smoke](142713_solver_accuracy_smoke/) | 読み出しの解き方（solve・eig・svd）の精度の比較（β 48 点、ケース 14、格子 141818_state_diagnostics_smoke） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（小規模の確認。高精度の基準を 50・100 桁、XV・ZY に広げた版。格子は 141818 の小規模の確認のもの）） |
| 14:33:13 | [143313_pre_check_hashes](143313_pre_check_hashes/) | 状態診断・数値解法の全確認の実行前の hash（コード・計画・入力・環境） | 完了 |
| 14:35:39 | [143539_state_diagnostics](143539_state_diagnostics/) | 128 ノードの状態診断と β の格子の候補（観測を使わない。点 × seed 1494、limit None） | 完了 |
| 14:36:35 | [143635_solver_accuracy](143635_solver_accuracy/) | 読み出しの解き方（solve・eig・svd）の精度の比較（β 49 点、ケース 162、格子 143539_state_diagnostics） | 完了 |
| 14:40:21 | [144021_diagnostics_solver_summary](144021_diagnostics_solver_summary/) | 状態診断（143539）と数値解法の全確認（143635）の整理と推奨案（新しい計算なし） | 完了 |
| 14:45:16 | [144516_beta_bound_checks](144516_beta_bound_checks/) | β の下限（T128-both・S256 の通常、1e−12〜1e−10 の高精度）と上端（1e5 を選んだ 9 件の 1e5〜1e7）の限定確認 | 完了 |
| 15:00:07 | [150007_structure_search_svd_smoke](150007_structure_search_svd_smoke/) | 128 ノード基準の構造・探索の探索（系列 ['current', 'wide']、構造 ['T128', 'S256']、反復 [1]、fold [0, 1, 2, 3]、n_init 8） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（SVD の経路の短い確認。系列 current・wide、構造 T128・S256、反復 1、fold 0〜3、n_init 8、予算 12・16。格子は短い確認用の仮の 35 点で、本探索の格子ではない）） |
| 15:21:07 | [152107_range_budget_smoke](152107_range_budget_smoke/) | 範囲と予算の診断（探索 results/2026-11-11/150007_structure_search_svd_smoke の記録からの再集計。構造 ['T128', 'S256']、反復 [1]、予算 [12, 16]） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（第 3 層の後処理の短い確認。structure_pairs.csv・structure_pair_signs.csv は対の向きが逆の旧版。152617 で置き換え）） |
| 15:26:17 | [152617_range_budget_smoke](152617_range_budget_smoke/) | 範囲と予算の診断（探索 results/2026-11-11/150007_structure_search_svd_smoke の記録からの再集計。構造 ['T128', 'S256']、反復 [1]、予算 [12, 16]） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了（第 3 層の後処理の短い確認。対の向きを直した版。150007 の短い確認を読むだけ）） |
| 15:28:50 | [152850_search_freeze](152850_search_freeze/) | 本探索（current・wide）の開始前の凍結：計画・コード・格子・入力・環境の hash と、コード・文書の写し | 完了 |
| 15:33:12 | [153312_structure_search_128](153312_structure_search_128/) | 128 ノード基準の構造・探索の探索（系列 ['current', 'wide']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 128） | 完了 |
| 18:45:26 | [184526_range_budget_diagnostics](184526_range_budget_diagnostics/) | 範囲と予算の診断（探索 results/2026-11-11/153312_structure_search_128 の記録からの再集計。構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、予算 [256, 512]） | 完了 |
| 18:46:05 | [184605_conditional_sections](184605_conditional_sections/) | 軸ごとの条件付きの断面（探索 results/2026-11-11/153312_structure_search_128、wide・tpe・予算 512、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]） | 完了 |
| 18:52:50 | [185250_search_inner_summary](185250_search_inner_summary/) | 本探索の内側の結果の要約表（results/2026-11-11/184526_range_budget_diagnostics と results/2026-11-11/184605_conditional_sections を読むだけ） | 完了 |
