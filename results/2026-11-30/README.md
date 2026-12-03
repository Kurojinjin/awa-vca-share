# 2026-11-30 の実行結果

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 01:13:40 | [ca_v4_power_checks/](ca_v4_power_checks/)（最後の実行 011340） | Ca 段階 0.5 第 4.0 版 full 203639 の保存結果での確かめ（critic 対応、新しい計算なし） | 完了 |
| 18:06:13 | [ca_stage_a/](ca_stage_a/)（最後の実行 180613） | Ca 計画の段階 A：採点の段（凍結の台帳の照合の後、外側評価の Ca の濃度別平均で採点し、分類・一致・報告を作る） | 完了 |
| 05:30:38 | [ca_stage_a_freeze_check/](ca_stage_a_freeze_check/)（最後の実行 053038） | 段階 A の凍結 results/2026-11-30/ca_stage_a/045928 の確認（台帳・予測の数・NaN・行数・逸脱・境界解。新しい計算なし、外側評価の Ca は読まない） | 完了 |
| 18:06:58 | [ca_stage_a_grid_end_split/](ca_stage_a_grid_end_split/)（最後の実行 180658） | 直接 Ca の β が格子の端かどうかで分けた直接 − ゲートつき（記述。採点 results/2026-11-30/ca_stage_a/180613・凍結 results/2026-11-30/ca_stage_a/045928） | 完了 |
| 18:33:57 | [ca_stage_a_waveforms/](ca_stage_a_waveforms/)（最後の実行 183357） | 段階 A の再現波形（採点の後の探索的な記述。凍結 results/2026-11-30/ca_stage_a/045928・採点 results/2026-11-30/ca_stage_a/180613。当てはめ・再採点・分類なし） | 完了 |
| 18:40:27 | [ca_stage_a_model_diagrams/](ca_stage_a_model_diagrams/)（最後の実行 184027） | 段階 A の Ca の 5 候補の構造の模式図（データ・当てはめなし。図の文言は英語） | 完了 |
| 19:04:51 | [ca_stage_a_model_figure/](ca_stage_a_model_figure/)（最後の実行 190451） | 段階 A の Ca の候補の構造図（V の方法図と同じ形式、日本語。計算なし、データは読まない） | 完了 |
| 19:31:25 | [ca_stage_a_fold_summary/](ca_stage_a_fold_summary/)（最後の実行 193125） | 段階 A の fold ごとの結果の一覧（採点 results/2026-11-30/ca_stage_a/180613・凍結 results/2026-11-30/ca_stage_a/045928 の表を並べ直すだけ） | 完了 |
| 20:12:54 | [record_cv_fold_layout/](record_cv_fold_layout/)（最後の実行 201254） | 記録単位 CV の 20 fold の内訳の表（data/record_cv/splits.csv を並べ直すだけ） | 完了 |
| 20:18:02 | [ca_split_figure/](ca_split_figure/)（最後の実行 201802） | Ca 段階 A の分割の方法図（V の方法図の図 2 と同じ形式。data/record_cv/splits.csv だけを読む） | 完了 |
| 21:22:30 | [ca_stage_a_report_materials/](ca_stage_a_report_materials/)（最後の実行 212230） | Ca 段階 A のレポート用の材料（V からの引き継ぎの表・接続図・fold ごとの結果の図。results/2026-11-30/ca_stage_a_fold_summary/193125/fold_summary.csv を読む） | 完了 |
| 21:44:16 | [ca_v_arm_figure/](ca_v_arm_figure/)（最後の実行 214416） | V の各構造（腕 A〜D2）に Ca をどう付けたかの図（計算なし、データは読まない） | 完了 |
| 22:19:16 | [ca_stage_a_ca_internals_figure/](ca_stage_a_ca_internals_figure/)（最後の実行 221916） | Ca 段階 A の Ca の段の中身（変数・更新式・係数）の図（計算なし、データは読まない） | 完了 |
| 23:37:51 | [ca_stage_a_page_data/](ca_stage_a_page_data/)（最後の実行 233751） | Ca 段階 A の報告ページ用の数値（results/2026-11-30/ca_stage_a/180613 の scores.csv を並べ直すだけ） | 完了 |
