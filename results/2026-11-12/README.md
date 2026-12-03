# 2026-11-12 の実行結果

## 同じ検証の組（移行前の形の索引。2026-11-17 に追記）

同じ名前の実行が複数ある検証。どれを使うかは、下の「実行の一覧」の状態の注記で確かめる（注記が無い組は、時刻の最も遅いものが最後の実行）。

| 検証 | 実行の数 | 実行フォルダ（時刻順） |
|---|---|---|
| outer_freeze_manifest | 4 | [004105](004105_outer_freeze_manifest/)、[004117](004117_outer_freeze_manifest/)、[004131](004131_outer_freeze_manifest/)、[005716](005716_outer_freeze_manifest/) |
| outer_run_checks | 2 | [011433](011433_outer_run_checks/)、[011456](011456_outer_run_checks/) |
| outer_figures | 2 | [023647](023647_outer_figures/)、[024746](024746_outer_figures/) |
| outer_waveforms | 2 | [024639](024639_outer_waveforms/)、[024650](024650_outer_waveforms/) |

## 実行の一覧

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 00:23:27 | [002327_small_beta_check](002327_small_beta_check/) | 実際に選ばれた小さい β（< 1e-10）の限定確認：内側と train3 の再適合で float の SVD 対 decimal の ZY（探索 results/2026-11-11/153312_structure_search_128） | 完了 |
| 00:28:26 | [002826_scale_record_diagnostics](002826_scale_record_diagnostics/) | input_scale と β* の関係の、記録だけの診断（探索 results/2026-11-11/153312_structure_search_128） | 完了 |
| 00:35:11 | [003511_inner_report_addendum](003511_inner_report_addendum/) | 内側の結果の報告（185250）の追補：表現の修正、探索の十分性、評価の対象、方法のラベルの件 | 完了 |
| 00:41:05 | [004105_outer_freeze_manifest](004105_outer_freeze_manifest/) | 外側の評価の前の凍結 manifest（探索 results/2026-11-11/153312_structure_search_128、streams を含む） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：失敗（manifest のファイルの重複で停止。004131 で置き換え）） |
| 00:41:17 | [004117_outer_freeze_manifest](004117_outer_freeze_manifest/) | 外側の評価の前の凍結 manifest（探索 results/2026-11-11/153312_structure_search_128、streams を含む） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：失敗（manifest のファイルの重複で停止。004131 で置き換え）） |
| 00:41:31 | [004131_outer_freeze_manifest](004131_outer_freeze_manifest/) | 外側の評価の前の凍結 manifest（探索 results/2026-11-11/153312_structure_search_128、streams を含む） | 完了（manifest.csv の sha256 7c9f94063c5e3b959aaa9eb83b82bb69ad6fa46e8884e58ac9630c41b4b88631） |
| 00:52:26 | [005226_inner_fold_deltas](005226_inner_fold_deltas/) | 内側の fold 別の差の表（外側の前に凍結、探索 results/2026-11-11/153312_structure_search_128） | 完了 |
| 00:53:14 | [005314_outer_prep_addendum](005314_outer_prep_addendum/) | 外側の評価の準備の追補：観測波形の記述計算という手順上の逸脱の記録、スケールの診断の表現の限定、方法のラベル | 完了 |
| 00:57:16 | [005716_outer_freeze_manifest](005716_outer_freeze_manifest/) | 外側の評価の前の凍結 manifest（探索 results/2026-11-11/153312_structure_search_128、streams を含む） | 完了（manifest.csv の sha256 7da67a384c92549ce351836c75f3eac70a8bff6b4632c104e76db235a1da0c90。004131 を置き換える正式の版） |
| 01:13:25 | [011325_outer_evaluation_128](011325_outer_evaluation_128/) | 外側の評価（探索 results/2026-11-11/153312_structure_search_128 の 480 snapshot、凍結 results/2026-11-12/005716_outer_freeze_manifest/manifest.csv） | 完了 |
| 01:14:33 | [011433_outer_run_checks](011433_outer_run_checks/) | 外側の評価の完了後の確認と出力の hash（results/2026-11-12/011325_outer_evaluation_128） | 削除（利用者の指示、2026-12-03。途中の版。元の状態：完了（ただし CSV を既定の精度で読んだため β* の照合が誤って false。読み方を直して置き換えた）） |
| 01:14:56 | [011456_outer_run_checks](011456_outer_run_checks/) | 外側の評価の完了後の確認と出力の hash（results/2026-11-12/011325_outer_evaluation_128） | 完了 |
| 01:15:48 | [011548_outer_report_tables](011548_outer_report_tables/) | 外側の評価の表を報告の順に並べ直したもの（results/2026-11-12/011325_outer_evaluation_128） | 完了 |
| 02:36:47 | [023647_outer_figures](023647_outer_figures/) | 外側の評価の図（results/2026-11-12/011325_outer_evaluation_128） | 削除（利用者の指示、2026-12-03。途中の版。元の状態：完了） |
| 02:46:39 | [024639_outer_waveforms](024639_outer_waveforms/) | 外側の評価の再現波形と held の観測の記述用の図（results/2026-11-12/011325_outer_evaluation_128） | 削除（利用者の指示、2026-12-03。途中の版。元の状態：完了（PNG の題で上付き数字のグリフが無く豆腐になったため、024650 で作り直し。数値は同じ）） |
| 02:46:50 | [024650_outer_waveforms](024650_outer_waveforms/) | 外側の評価の再現波形と held の観測の記述用の図（results/2026-11-12/011325_outer_evaluation_128） | 削除（利用者の指示、2026-12-03。修論で使わない系列（①・②）の図。元の状態：完了） |
| 02:47:46 | [024746_outer_figures](024746_outer_figures/) | 外側の評価の図（results/2026-11-12/011325_outer_evaluation_128） | 削除（利用者の指示、2026-12-03。修論で使わない系列（①・②）の図。元の状態：完了） |
| 04:01:17 | [040117_v_metric_checks](040117_v_metric_checks/) | V の評価指標の確認（docs/v_metric_plan.md 第 3 版、モデルの予測は使わない） | 完了 |
| 04:11:57 | [041157_v_metric_checks_fixed_n](041157_v_metric_checks_fixed_n/) | 合成試験の N を固定の分母で計算し直す（元：results/2026-11-12/040117_v_metric_checks） | 完了 |
| 04:16:42 | [041642_v_metric_freeze](041642_v_metric_freeze/) | V の主指標 N0 の凍結（仕様と sha256） | 完了 |
| 04:34:34 | [043434_v_search_timing](043434_v_search_timing/) | 4 濃度 LOCO での V の探索の時間の確認（n_init 8、予算 16、wide の S128・S256・T128-both の反復 1。得点は見ない・使わない。本探索には使わない） | 完了 |
| 04:59:14 | [045914_v_search_freeze](045914_v_search_freeze/) | 4 濃度 LOCO での V の探索の前の凍結（計画・コード・設定・テスト・環境の sha256） | 完了 |
| 15:55:50 | [155550_v_search](155550_v_search/) | 4 濃度 LOCO での V の探索（N0、n_init 128、予算 [256, 512, 1024]、選択用 seed 10 個） | 完了（探索 60 本は終了。集約は CSV 6 種まで作成し、REPORT.md の書き出しで例外（improvement の列名が整数）。確認と報告の表は 225558_v_search_checks） |
| 22:55:58 | [225558_v_search_checks](225558_v_search_checks/) | V の探索の完了後の完全性の確認と報告の表（results/2026-11-12/155550_v_search） | 完了 |
