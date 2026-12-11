# main から消したコード（2026-12-10）

- 方針：`docs/current/common_base_plan.md`（整理の仕様）、`docs/current/code_retention_plan.md`（何を残すか）。利用者の判断は code_retention_plan.md の 9 節。
- 消したのは main の最新だけで、履歴とブランチには残っている。`coupled-64start`（= 整理の前の 07619931）から取り出せる：`git show coupled-64start:<パス>`（開始点 4 の区切りは `coupled-4start`）。
- 結果フォルダ・data・凍結の manifest は変えていない。結果の REPORT・config.json がここに載るスクリプト名を書いていても、この表から辿れる。
- 「出した結果フォルダ」は、`results/` の下で、スクリプトの検証の名前（run_folder の第 1 引数。移行前は HHMMSS_<名前>）に一致するもの。一致しない場合は空欄にした。

## Ca 段階 A の図・資料（単発の記述・確認・資料作り）

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| ca_split_figure.py | Ca 段階 A の分割の方法図（V の方法図 figures/v_method/make_method_figures.py の図 2 と同じ形式）。 | 2026-11-30/ca_split_figure/201802 | `git show coupled-64start:ca_split_figure.py` |
| ca_stage_a_ca_internals_figure.py | Ca 段階 A の Ca の段の中身（変数・更新式・係数）の図。V の方法図と同じ形式。計算なし、データは読まない。 | 2026-11-30/ca_stage_a_ca_internals_figure/221916 | `git show coupled-64start:ca_stage_a_ca_internals_figure.py` |
| ca_stage_a_model_diagrams.py | Ca 段階 A の 5 候補（直接 Ca・線形・整流版・ゲートつき・exp）の構造の模式図（データ・当てはめなし）。 | 2026-11-30/ca_stage_a_model_diagrams/184027 | `git show coupled-64start:ca_stage_a_model_diagrams.py` |
| ca_stage_a_model_figure.py | Ca 段階 A の候補の構造図（V の方法図 figures/v_method/make_method_figures.py の図 1 と同じ形式）。計算なし、データは読まない。 | 2026-11-30/ca_stage_a_model_figure/190451 | `git show coupled-64start:ca_stage_a_model_figure.py` |
| ca_stage_a_page_data.py | Ca 段階 A の報告ページ用の数値（採点の scores.csv を並べ直すだけ。新しい計算・採点・分類なし）。 | 2026-11-30/ca_stage_a_page_data/233751 | `git show coupled-64start:ca_stage_a_page_data.py` |
| ca_stage_a_report_materials.py | Ca 段階 A のレポート用の材料（新しい当てはめ・採点なし。凍結・採点済みのファイルを読むだけ）。 | 2026-11-30/ca_stage_a_report_materials/212230 | `git show coupled-64start:ca_stage_a_report_materials.py` |
| ca_stage_a_fold_summary.py | Ca 段階 A：fold ごとの結果の一覧（保存済みの採点と凍結の表を並べ直すだけ。新しい計算・採点・分類なし）。 | 2026-11-30/ca_stage_a_fold_summary/193125 | `git show coupled-64start:ca_stage_a_fold_summary.py` |
| ca_stage_a_grid_end_split.py | 段階 A：直接 Ca の β が格子の端の fold と、そうでない fold に分けた、直接 − ゲートつきの数（記述。判定には使わない）。 | 2026-11-30/ca_stage_a_grid_end_split/180658 | `git show coupled-64start:ca_stage_a_grid_end_split.py` |
| ca_stage_a_freeze_check.py | 段階 A の凍結の段の結果を確かめる（新しい計算・当てはめなし。外側評価の Ca は読まない）。 | 2026-11-30/ca_stage_a_freeze_check/053038 | `git show coupled-64start:ca_stage_a_freeze_check.py` |
| ca_stage_a_waveforms_grid.py | Ca 段階 A：V 5 構造 × Ca 5 候補（25 の組み合わせ）の再現波形の格子（採点の後の探索的な記述。判定・分類には使わない）。 | 2026-12-01/ca_stage_a_waveforms_grid/055509 ほか 4 実行 | `git show coupled-64start:ca_stage_a_waveforms_grid.py` |
| ca_v_arm_figure.py | V の各構造（腕 A・B・C・D1・D2）に、Ca 段階 A で Ca をどう付けたかの図（計算なし、データは読まない）。 | 2026-11-30/ca_v_arm_figure/214416 | `git show coupled-64start:ca_v_arm_figure.py` |

## Ca 段階 0.5 の確認（単発の記述・確認・資料作り）

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| ca_amplitude_precheck.py | Ca 計画 第 4.0 版 付録 B1 の振幅・遅れの事前検査だけを、全 20 fold で実行して保存する（外側学習 48 の Ca だけを読む。当てはめ・合成なし）。 | 2026-11-29/ca_amplitude_precheck/201714 | `git show coupled-64start:ca_amplitude_precheck.py` |
| ca_recovery_noise_floor.py | 段階 0.5（ca_prior_sensitivity full）の回復の判定の切り分け（docs/ca_record_cv_plan.md 第 3.4 版、結果を見た後の診断）。 | 2026-11-28/ca_recovery_noise_floor/124517 | `git show coupled-64start:ca_recovery_noise_floor.py` |
| ca_v4_power_checks.py | 段階 0.5（第 4.0 版）full 203639 の保存結果だけで、critic の指摘のうち確かめられる点を確かめる（新しい計算・学習なし）。 | 2026-11-30/ca_v4_power_checks/011340 | `git show coupled-64start:ca_v4_power_checks.py` |
| ca_plan_v_arm_checks.py | Ca 計画（docs/ca_record_cv_plan.md 第 1 版）への critic の指摘 1-1・4-3 を、凍結した V の予測だけで確かめる（Ca は読まない）。 | 2026-11-28/ca_plan_v_arm_checks/005356 | `git show coupled-64start:ca_plan_v_arm_checks.py` |

## 結合モデルの事後の確認（単発の記述・確認・資料作り）

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| bound_summary.py | 結合モデルの本評価で、係数が範囲のどちらの端にどれだけ張り付いたかの一覧（記述。⑥ 境界の方針を決める材料、2026-12-04 利用者の依頼）。 | 2026-12-04/bound_summary/195753 | `git show coupled-64start:bound_summary.py` |
| chi_zm_sensitivity.py | χ_zm の上限を 1000 に広げた感度確認（docs/coupled/chi_zm_sensitivity_plan.md、2026-12-04 利用者が承認）。 | 2026-12-04/chi_zm_sensitivity/200755 | `git show coupled-64start:chi_zm_sensitivity.py` |
| h2_peak_checks.py | H2 の山の誤差の追加の点検（docs/current/explanatory_models_plan.md 第 3 版 6 節。利用者が承認 2026-12-07）。 | 2026-12-07/h2_peak_checks/103130 | `git show coupled-64start:h2_peak_checks.py` |
| v_drive_decomposition.py | 結合モデルの V を、駆動の 3 項の寄与に分ける（記述。2026-12-04、利用者が承認した進め方の ④）。 | 2026-12-04/v_drive_decomposition/141129 | `git show coupled-64start:v_drive_decomposition.py` |
| v_peak_alignment.py | Fig1D の V の刺激直後の山を、記録ごとに見る（記述。2026-12-04、利用者が承認した進め方の ②）。 | 2026-12-04/v_peak_alignment/140550 | `git show coupled-64start:v_peak_alignment.py` |
| coupling_scale_check.py | 結合モデルの強さの係数のスケールの確認（保存済みの本評価の係数と予測を数えるだけ。当てはめ・時系列の再計算はしない）。 | 2026-12-09/coupling_scale_check/115149 | `git show coupled-64start:coupling_scale_check.py` |
| train_side_fit.py | 学習側への当てはまり（記述。当てはめ・判定・探索はしない。利用者の依頼 2026-12-08）。 | 2026-12-08/train_side_fit/094052 | `git show coupled-64start:train_side_fit.py` |
| ca_filter_removed.py | 観測フィルタ K（τ_K = 0.4 s）を外した Ca の波形（記述。当てはめ・判定・探索はしない。利用者の依頼 2026-12-08）。 | 2026-12-08/ca_filter_removed/082717、2026-12-08/ca_filter_removed/092600 | `git show coupled-64start:ca_filter_removed.py` |
| ca_filter_removed_views.py | ca_filter_removed の保存波形の別の描き方 2 つ（記述。新しい順伝播・当てはめ・判定はしない。利用者の依頼 2026-12-08）。 | 2026-12-08/ca_filter_removed/082717、2026-12-08/ca_filter_removed/092600 | `git show coupled-64start:ca_filter_removed_views.py` |
| optimization_budget_followup.py | 最適化の量の確認（134723）の critic の指摘への追加の確認（保存結果だけ。当てはめ直しはしない。2026-12-08）。 | 2026-12-08/optimization_budget_followup/140947 | `git show coupled-64start:optimization_budget_followup.py` |
| representative_rule_followup.py | 代表解の規則の感度（115346）への critic と外部レビューの指摘を、保存済みの結果だけで確かめる（当てはめ直しはしない）。 | 2026-12-09/representative_rule_followup/121650 | `git show coupled-64start:representative_rule_followup.py` |
| main_reproduction_check.py | 段階 3 の実装の確認（docs/coupled/ca_readout_state_plan.md 3 節・9 節）：保存した main_r3 の予測を、今のコードで (1) 保存した係数から順伝播、(2) 当てはめ直し、で再現できるかを数セルで確かめる。 | （結果フォルダなし。標準出力だけ） | `git show coupled-64start:main_reproduction_check.py` |

## 結合モデルの準備（単発の記述・確認・資料作り）

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| coupled_quick_check.py | 結合モデル（V と Ca が同じ m・q を通る）の簡略な確認（docs/coupled/coupled_quick_check_plan.md 確定版、2026-12-01）。探索的で、修論の主張や判定には使わない。 | 2026-12-01/coupled_quick_check/081607、2026-12-01/coupled_quick_check/081854 | `git show coupled-64start:coupled_quick_check.py` |
| coupled_stage0_timing.py | 結合モデルの第 0 段：時間の測定（docs/coupled/coupled_evaluation_plan.md 2 節）。探索的な測定で、判定には使わない。 | 2026-12-02/coupled_stage0_timing/230627、2026-12-02/coupled_stage0_timing/233442、2026-12-02/coupled_stage0_timing/235830 | `git show coupled-64start:coupled_stage0_timing.py` |
| low_concentration_check.py | 10⁻⁹ の分母・雑音と、Ca の基線の下がり（褪色）の記述（2026-12-02、利用者の指示）。 | 2026-12-02/low_concentration_check/140623 | `git show coupled-64start:low_concentration_check.py` |
| noise_floor_check.py | 主の採点（1/d²、4 濃度）での雑音の床と、学習平均・0 の得点（2026-12-02、利用者の指示）。 | 2026-12-02/noise_floor_check/143054 | `git show coupled-64start:noise_floor_check.py` |

## V の記述・資料（単発の記述・確認・資料作り）

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| v_conclusion_overview.py | V の記録単位 CV（20 fold）の比較構成と、結果から言える範囲の概観図（2026-11-25、利用者の依頼）。 | 2026-11-25/v_conclusion_overview/164253 | `git show coupled-64start:v_conclusion_overview.py` |
| v_conclusion_csv_check.py | V の結論ページ（Notion、2026-11-27）の数値を、保存済みの CSV と照合する（新しい計算・学習なし）。 | 2026-11-29/v_conclusion_csv_check/193920 | `git show coupled-64start:v_conclusion_csv_check.py` |
| v_waveforms_heldout.py | V の再現波形の格子（取り置きの対応を保つ。V の検証の凍結を読むだけで、新しい当てはめ・採点なし）。 | 2026-12-01/v_waveforms_heldout/062448 | `git show coupled-64start:v_waveforms_heldout.py` |
| v_ca_record_covariation_checks.py | V と Ca の記録ごとの対応：critic の後の追加の確認（docs/coupled/v_ca_record_covariation_plan.md 付録）。 | 2026-12-01/v_ca_record_covariation/100745、2026-12-01/v_ca_record_covariation/102619 | `git show coupled-64start:v_ca_record_covariation_checks.py` |
| record_cv_fold_layout.py | 記録単位 CV の 20 fold の内訳の表（分割表 data/record_cv/splits.csv を並べ直すだけ。V・Ca のデータは読まない）。 | 2026-11-30/record_cv_fold_layout/201254 | `git show coupled-64start:record_cv_fold_layout.py` |
| record_cv_expansion_figures.py | 記録単位 CV の展開（20 fold）の結果の図表（2026-11-25、利用者と合意した計画）。 | 2026-11-25/record_cv_expansion_figures/140450 | `git show coupled-64start:record_cv_expansion_figures.py` |
| record_cv_expansion_ledger_report.py | 記録単位 CV の展開の凍結台帳の報告（採点の前）。台帳と、各段の結果フォルダの記録（選択・凍結・データ分離・共有状態・作業の記録・ログ）だけを読む。 | 2026-11-25/record_cv_expansion_ledger_report/114716 | `git show coupled-64start:record_cv_expansion_ledger_report.py` |
| record_cv_expansion_supplement.py | 記録単位 CV の展開の集計への補足（2026-11-25）。保存済みの記録だけを読み、新しい計算・採点はしない。 | 2026-11-25/record_cv_expansion_supplement/115746 | `git show coupled-64start:record_cv_expansion_supplement.py` |

## 日本語の構成図（英語版 model_architecture_ml・model_structure_figures_en がある）（単発の記述・確認・資料作り）

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| model_architecture_figure.py | 結合モデル（spec A.3）の構成図（修論用、2026-12-03、利用者の依頼）。 | 2026-12-03/model_architecture_figure/112942 | `git show coupled-64start:model_architecture_figure.py` |
| model_structure_figures.py | 結合モデルと比べる相手の構造図（指導教員への共有用・修論用、2026-12-03、利用者の依頼）。 | 2026-12-03/model_structure_figures/122907 | `git show coupled-64start:model_structure_figures.py` |

## リザバーの縮約（単発の記述・確認・資料作り）

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| reservoir_effective_dim.py | リザバーの状態の有効な次元（docs/coupled/reservoir_reduction_plan.md の段階 0）。観測は使わない。 | 2026-12-01/reservoir_effective_dim/151347 | `git show coupled-64start:reservoir_effective_dim.py` |
| pc_readout_reconstruction.py | リザバーの上位の主成分だけを読み出したときの、V と Ca の濃度別平均の再現（docs/coupled/reservoir_reduction_plan.md 付録）。 | 2026-12-02/pc_readout_reconstruction/054427 | `git show coupled-64start:pc_readout_reconstruction.py` |

## B1 と構造探索（旧い枠組み。リッジの部品・評価の窓・pyplot は先に awa_vca の共通の場所へ移した）

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| run.py | B1 を 1 回学習して評価し、results/<日時>_<config 名>/ に保存する。 | 2026-11-09/175603_pilot、2026-11-09/175614_search_selected | `git show coupled-64start:run.py` |
| structure_search_128.py | 128 ノード基準での構造・探索範囲・最適化方法の探索（docs/structure_search_128_revision_plan.md）。 | 2026-11-11/153312_structure_search_128（ほか本探索の関連の記録は docs/voltage/structure_search_128_conclusion.md） | `git show coupled-64start:structure_search_128.py` |
| structure_search_128_collect.py | structure_search_128.py の結果フォルダの集約：stream ごとの記録を表にまとめ、診断と REPORT.md を書く。 | （structure_search_128 の結果の集約） | `git show coupled-64start:structure_search_128_collect.py` |

awa_vca の B1 固有の部品（結果フォルダは出さない。run.py と structure_search_128.py の部品）：

| 名前 | 目的（docstring の 1 行目） | 取り出し方 |
|---|---|---|
| awa_vca/model.py  | B1（gated_ca_v1）：刺激 → RS → RV → 線形の読み出し V̂ → ゲート → 一定ゲインの流入 → Ca の蓄積・除去 → K → F̂Ca。 | `git show coupled-64start:awa_vca/model.py` |
| awa_vca/train.py （リッジの部品は awa_vca/ridge_readout.py へ移した。段階 B・select_beta は消した） | 学習：段階 A（V の読み出し、リッジ）→ 段階 B（Ca の係数、有界の非線形最小二乗）。使うのは train の記録だけ。 | `git show coupled-64start:awa_vca/train.py` |
| awa_vca/evaluate.py （評価の窓 PHASES・PEAK_WINDOW・features は awa_vca/waveform_features.py へ移した） | 評価。予測 (T,) を、その濃度の実測（個体 (recordings, T) と個体平均 (T,)）と比べる。窓は旧版と同じ。 | `git show coupled-64start:awa_vca/evaluate.py` |
| awa_vca/nested_selection.py  | 入れ子の濃度 LOCO での構造・探索の選択に使う純粋な関数（docs/structure_search_128_revision_plan.md）。 | `git show coupled-64start:awa_vca/nested_selection.py` |
| awa_vca/plot.py （`_pyplot` は awa_vca/waveform_figures.pyplot へ移した） | 図。評価した全濃度を並べる（良い例だけを選ばない）。灰 = 実測の個体、色 = 実測の個体平均、黒破線 = 予測（刺激だけから生成）。 | `git show coupled-64start:awa_vca/plot.py` |

消した設定（B1・構造探索だけが使った）：`configs/pilot.json`・`configs/search_selected.json`（run.py）、`configs/beta_grid_search_35.json`（structure_search_128 の β の格子。結果フォルダの beta_grid.json に写しがある）。取り出し方は同じ（`git show coupled-64start:configs/<名前>`）。

消したテスト：`tests/test_chi_zm_sensitivity.py`・`tests/test_h2_peak_checks.py`・`tests/test_v_peak_alignment.py`（消したスクリプトだけを試すテスト）。`tests/test_model.py` は、残る部品を試す部分を `tests/test_data_calcium.py`（data・calcium）と `tests/test_ridge_readout.py`（リッジ）に分け、B1 のモデルを試す部分（model・reservoir の予測）は消した。

## 記録単位 CV・Ca 段階 0.5・段階 A の実行スクリプトと数値照合（2026-12-10、利用者が案 D を選択）

消した理由：`awa_vca/record_cv_objective.py` などの凍結済みのコードの sha256 を、`record_cv_timing.check_validated_code` が `results/2026-11-22/formal_numeric_checks/200843/code_sha256.csv` と照合していた。整理でコードを動かすと照合が通らない。保存した結果・凍結の manifest・awa_vca の部品は残してある（`code_retention_plan.md` 9 節の案 D）。残したもの：`record_cv_splits.py`・`v_waveform_figures_en.py`・`metric_checks.py`・`metric_checks_fixed_n.py`・`optimization_budget_check.py`。

| 名前 | 目的（docstring の 1 行目） | 出した結果フォルダ | 取り出し方 |
|---|---|---|---|
| record_cv_inner.py | 記録単位 CV の限定実験（分割セット 1・外側 fold 1 の内側 3 fold）：作業の一覧を作り、複数のプロセスで実行し、集計する。 | 2026-11-23/record_cv_inner/031609 ほか（23 実行、2026-11-23〜2026-11-25） | `git show coupled-64start:record_cv_inner.py` |
| record_cv_aggregate.py | 記録単位 CV の内側の最終集計（record_cv_inner.py が、全作業が完了したときだけ呼ぶ）。主のプロセスだけが書く。既にあるファイルは上書きしない。 |  | `git show coupled-64start:record_cv_aggregate.py` |
| record_cv_timing.py | 記録単位 CV の本実験の計算予算を決めるための時間測定（監視側）。性能の比較・選択・採点はしない。 | 2026-11-22/record_cv_timing/191127、2026-11-22/record_cv_timing/211742、2026-11-22/record_cv_timing/215918 | `git show coupled-64start:record_cv_timing.py` |
| record_cv_timing_worker.py | 時間測定のワーカー（record_cv_timing.py が起動し、外から 300 秒で止める）。作業の一覧 plan.json を上から順に実行する。 |  | `git show coupled-64start:record_cv_timing_worker.py` |
| record_cv_outer_refit.py | 記録単位 CV の限定実験（分割セット 1・外側 fold 1）：外側の再学習（第 1 段）。docs/voltage/v_record_cv_outer_plan.md、docs/voltage/v_record_cv_design.md（第 5 版）4.1〜4.6・7.1〜7.2 節。 | 2026-11-23/record_cv_outer_refit/085605 ほか（22 実行、2026-11-23〜2026-11-25） | `git show coupled-64start:record_cv_outer_refit.py` |
| record_cv_outer_score.py | 記録単位 CV の限定実験（分割セット 1・外側 fold 1）：外側の採点（第 2 段）。docs/voltage/v_record_cv_outer_plan.md、docs/voltage/v_record_cv_design.md（第 5 版）4.1・4.4・4.5・4.6 節。 | 2026-11-23/record_cv_outer_score/104237 ほか（22 実行、2026-11-23〜2026-11-25） | `git show coupled-64start:record_cv_outer_score.py` |
| record_cv_expansion.py | 記録単位 CV の展開：残りの外側 fold（5 分割セット × 4 fold から既存の (1,1) を除いた 19 fold）の内側選択・外側の再学習・凍結を、fold を 1 つずつ順に実行する。 | 2026-11-24/record_cv_expansion/233355 | `git show coupled-64start:record_cv_expansion.py` |
| record_cv_expansion_aggregate.py | 記録単位 CV の展開の集計（採点の後に使う）。docs/voltage/v_record_cv_expansion_plan.md の 4・6・11 節。 | 2026-11-25/record_cv_expansion_aggregate/115611、2026-11-25/record_cv_expansion_aggregate/REPORT_annotation_log.md | `git show coupled-64start:record_cv_expansion_aggregate.py` |
| v_waveform_comparison.py | 記録単位 CV の 20 fold：観測の濃度別平均と、凍結した外側の予測の波形を並べる（記述的な可視化。2026-11-27、利用者と合意した計画）。 | 2026-11-27/v_waveform_comparison/225718 | `git show coupled-64start:v_waveform_comparison.py` |
| voltage_numeric_checks.py | D1・D2 の実装の数値照合 N1〜N10（docs/voltage/v_record_cv_design.md 8 節）。合成の入力だけを使い、実データは読まない。 | 2026-11-22/voltage_numeric_checks/081524、2026-11-22/voltage_numeric_checks/082028、2026-11-22/voltage_numeric_checks/162807 | `git show coupled-64start:voltage_numeric_checks.py` |
| ca_prior_sensitivity.py | 段階 0.5（事前感度解析）の実行（docs/ca_record_cv_plan.md 第 3.3 版の 6 節・6.2.1 節・10.1 節）。 | 2026-11-28/ca_prior_sensitivity/035535、2026-11-28/ca_prior_sensitivity/042247 | `git show coupled-64start:ca_prior_sensitivity.py` |
| ca_prior_sensitivity_v4.py | 段階 0.5（第 4.0 版）の実行（docs/ca_record_cv_plan_v4.md 2〜5 節・9 節、付録 A1・A2。書いていない節は docs/ca_record_cv_plan.md 第 3.5 版）。 | 2026-11-29/ca_prior_sensitivity_v4/195705、2026-11-29/ca_prior_sensitivity_v4/202759、2026-11-29/ca_prior_sensitivity_v4/203639 | `git show coupled-64start:ca_prior_sensitivity_v4.py` |
| ca_stage05_decision.py | 段階 0.5 の結果（ca_prior_sensitivity full）から、第 2 回の承認の判断資料を作る（docs/ca_record_cv_plan.md 第 3.4 版 10.1 節）。 | 2026-11-28/ca_stage05_decision/054534 | `git show coupled-64start:ca_stage05_decision.py` |
| ca_stage_a.py | 段階 A の凍結の段（docs/ca_stage_a_scope.md 2・5・6 節、docs/ca_record_cv_plan_v4_appendix_d.md D6）。 | 2026-11-30/ca_stage_a/033130、2026-11-30/ca_stage_a/045928、2026-11-30/ca_stage_a/180613 | `git show coupled-64start:ca_stage_a.py` |
| ca_stage_a_score.py | 段階 A の採点の段（docs/ca_stage_a_scope.md 3 節、docs/ca_record_cv_plan_v4_appendix_d.md D2〜D4・D6）。 | 2026-11-30/ca_stage_a/180613（検証の名前は ca_stage_a） | `git show coupled-64start:ca_stage_a_score.py` |
| ca_stage_a_waveforms.py | Ca 段階 A：採点の後の、再現波形の記述（探索的。判定・分類には使わない）。 | 2026-11-30/ca_stage_a_waveforms/183357 | `git show coupled-64start:ca_stage_a_waveforms.py` |

消したテスト：`tests/test_record_cv_expansion.py`（46 本）・`tests/test_record_cv_timing.py`（10 本）（消したスクリプトだけを試すテスト）と、`tests/fake_stage.py`（それらだけが使う偽の段）。残るテストの中から、消したスクリプトを呼ぶ（直接、または消したスクリプトを走らせる補助関数を通して呼ぶ）184 本も消した。残したテストは、awa_vca の部品と record_cv_splits を試す。

| テストのファイル | 消した本数 | 残した本数 | 消した内容 |
|---|---|---|---|
| tests/test_acceptance_rule.py | 11 | 3 | record_cv_timing の継続の流れ（run_series、voltage_numeric_checks の補助）。least_squares の gtol・一次条件の 3 本は残した |
| tests/test_voltage_models.py | 31 | 23 | voltage_numeric_checks の照合 check_n*・main と、それを補助に使う式の確認 |
| tests/test_record_cv_scoring.py | 4 | 7 | record_cv_aggregate の対象・選択の規則 |
| tests/test_ca_prior_sensitivity.py | 26 | 29 | ca_prior_sensitivity.py の fold の処理・境界の書き出し・再開 |
| tests/test_ca_prior_sensitivity_v4.py | 17 | 22 | ca_prior_sensitivity_v4.py の fold の処理・事前検査・再開 |
| tests/test_ca_stage_a.py | 30 | 9 | ca_stage_a.py・ca_stage_a_score.py の凍結・採点・時間測定の通し |
| tests/test_record_cv_inner.py | 36 | 4 | record_cv_inner.py・record_cv_aggregate.py の実行器・再開・集計 |
| tests/test_record_cv_outer.py | 29 | 2 | record_cv_outer_refit.py・record_cv_outer_score.py の実行・再開・採点 |

`test_ca_prior_sensitivity_v4.py` と `test_ca_stage_a.py` の「コードに Cholesky の直接 Ca がない」検査は、消したモジュールのファイルを開く検査だったので、2026-12-10 の次の節の整理で消した。

消した設定（消したスクリプトだけが使った）：`configs/record_cv_expansion.json`、`configs/record_cv_timing.json`・`configs/record_cv_timing_continuation.json`・`configs/record_cv_timing_other_points.json`。残る `configs/convergence_diagnostic.json` の `base_config` は消した `configs/record_cv_timing.json` を指す（このスクリプトは 2026-12-10 の整理で消えており、config は未使用。取り出すには `git show coupled-64start:configs/record_cv_timing.json`）。

## テストからしか使われなくなった awa_vca のモジュール（2026-12-10、階層化の前に消した）

消した理由：使うスクリプトを先に消した結果、テスト以外に import するものがなくなった。結果フォルダは出さない部品なので、「出した結果フォルダ」の列は無い。

| 名前 | 目的（docstring の 1 行目） | 取り出し方 |
|---|---|---|
| awa_vca/ca_power_synthesis.py | 段階 0.5（第 4.0 版）の純粋関数（docs/ca_record_cv_plan_v4.md 2〜4 節・9 節、付録 A1・A2）。ファイルは読まない・書かない。 | `git show coupled-64start:awa_vca/ca_power_synthesis.py` |
| awa_vca/ca_stage_a.py | 段階 A の凍結の段：fold ごとの当てはめと予測（docs/ca_stage_a_scope.md 2.2〜2.5 節、計画書 第 3.5 版 5・6.2.1 節、第 4.0 版 4.3 節、付録 B2・D5）。 | `git show coupled-64start:awa_vca/ca_stage_a.py` |
| awa_vca/coupled_model.py | 結合モデル（V と Ca が同じ m・q を通る）の簡略な確認の純粋関数（docs/coupled/coupled_quick_check_plan.md 2・3・5・6 節）。ファイルは読まない・書かない。 | `git show coupled-64start:awa_vca/coupled_model.py` |
| awa_vca/record_cv_outer.py | 記録単位 CV の外側の計算の本体（docs/voltage/v_record_cv_outer_plan.md、docs/voltage/v_record_cv_design.md 4.1〜4.6・7.1 節）。ファイルの読み書きはしない。 | `git show coupled-64start:awa_vca/record_cv_outer.py` |
| awa_vca/direct_ca_inner.py | 直接 Ca の β の内側選択と、外側学習での学び直し（docs/ca_record_cv_plan_v4.md 4.3 節、付録 A2-6）。ファイルは読まない・書かない。 | `git show coupled-64start:awa_vca/direct_ca_inner.py` |
| awa_vca/direct_ca.py | 直接 Ca（K 付き）：リザバーの状態から Ca を線形に読み出し、観測フィルタ K を通す（docs/b1/ca_pathway_plan.md 第 2 版）。 | `git show coupled-64start:awa_vca/direct_ca.py` |
| configs/coupled_quick_check.json | coupled_quick_check.py の設定（結合モデルの簡略な確認、2026-12-01）。 | `git show coupled-64start:configs/coupled_quick_check.json` |
| configs/coupled_stage0_timing.json | coupled_stage0_timing.py の設定（結合モデルの第 0 段、時間の測定、2026-12-02）。 | `git show coupled-64start:configs/coupled_stage0_timing.json` |

消したテスト：`tests/test_coupled_model.py`（丸ごと）、`tests/test_record_cv_outer.py`（丸ごと）、`tests/test_ca_prior_sensitivity_v4.py`（丸ごと。残る部品を試す関数が無かった）。`tests/test_ca_stage_a.py` は、消した部品を使う 3 関数（`test_direct_beta_selection_uses_the_shared_functions_and_the_shared_denominators`・`test_beta_selection_functions_do_not_take_the_voltage_prediction`・`test_sigma_alternate_is_the_best_endpoint_of_the_other_class`）と、消したファイルを開く `test_new_code_does_not_use_the_cholesky_direct_ca_or_legacy`、それらだけが使う補助・フィクスチャを消し、残りの 5 関数（ca_stage_a_inputs・ca_stage_a_scoring・ca_data を試す）は残した。

## 移したもの（消してはいない。import を書き換えた）

2026-12-10 の階層化で、`awa_vca/` の中をさらに層ごとのサブパッケージに分けた（`docs/current/common_base_plan.md` 4 節）。下の表の「先」は、階層化の後のパス。

| 移した部品 | 元 | 先 |
|---|---|---|
| V の評価指標（ファイルごと） | v_metrics.py | awa_vca/voltage/metrics.py |
| 時間と濃度の定数 FS・PRE・WINDOW・T・T_PRE・FOUR・ALL_C・FOUR_INDEX・SPLITS、pre_slope・rms・spread | concentration_weight_check.py・beta_scale_check.py | awa_vca/base/timebase.py |
| reservoir_states・features・inner_curve、β の格子（`betas()`） | pc_readout_reconstruction.py・beta_scale_check.py | awa_vca/record_cv/pc_readout.py |
| Fig1D の記録の読み込み load と PRE、train の 48 記録の load_train と check_source_hashes | v_ca_record_covariation.py・structure_search_128.py・run.py | awa_vca/base/record_load.py（PRE は timebase） |
| リッジ gram_terms・solve_readout・design_matrix・ridge_svd | awa_vca/train.py | awa_vca/base/ridge_readout.py |
| 評価の窓 PHASES・PEAK_WINDOW・_frames・features | awa_vca/evaluate.py | awa_vca/base/waveform_features.py |
| 波形の図 train_means・fold_summary・draw と pyplot | coupled_waveforms.py・awa_vca/plot.py | awa_vca/figures/waveforms.py |
| 早い山の比 early_ratio | train_side_fit.py | optimization_budget_check.py |

（2026-12-10 追記）Markdown の表を作る `markdown_table` を `awa_vca/calcium/stage_a_scoring.py` から `awa_vca/base/markdown.py` に移した（Ca と関係なく、結合モデルの判定などのスクリプトが使うため）。


## ルートのスクリプトを analyses/ に移したもの（2026-12-10、消してはいない。git mv で名前を変えた）

- 計画：`docs/current/common_base_plan.md` 5 節。リポジトリの根から `python -m analyses.<系列>.<名前> …` で実行する。引数は変わらない。run_folder に渡す検証の名前（results の並び）も変わらない。
- 過去の REPORT・計画書・handoff・docs/history に書いた旧い実行コマンド（`python <旧名>.py …`）は直していない。次の表で新しい実行コマンドに読み替える。
- sha256 を記録する一覧（CODE_FILES など）は新しいパスに書き換えたので、これ以降の config.json の sha256 のキーは新しいパスになる。それ以前の結果フォルダのキーは旧い名前のまま。
- 記述用の `data_properties` が部品になっていた t50・peak_of・smooth・frames・SIGMAS・PEAK_SIGMA・PEAK_WINDOW は `awa_vca/base/response_timing.py` に移した（prediction_timing・optimization_budget はここから import。properties も同じものを使う）。
- 取り出し方：移す前の形は `git show coupled-64start:<旧パス>`、移した後は main の `analyses/…`。

| 旧パス | 新パス | 実行コマンド（新） |
|---|---|---|
| record_cv_splits.py | analyses/splits/fig1d.py | `python -m analyses.splits.fig1d` |
| fig5_record_cv_splits.py | analyses/splits/fig5.py | `python -m analyses.splits.fig5` |
| data_properties.py | analyses/data_description/properties.py | `python -m analyses.data_description.properties` |
| v_ca_record_covariation.py | analyses/data_description/v_ca_covariation.py | `python -m analyses.data_description.v_ca_covariation` |
| beta_scale_check.py | analyses/data_description/beta_scale_check.py | `python -m analyses.data_description.beta_scale_check` |
| concentration_weight_check.py | analyses/data_description/concentration_weight_check.py | `python -m analyses.data_description.concentration_weight_check` |
| metric_checks.py | analyses/v_metric/checks.py | `python -m analyses.v_metric.checks` |
| metric_checks_fixed_n.py | analyses/v_metric/checks_fixed_n.py | `python -m analyses.v_metric.checks_fixed_n` |
| coupled_search.py | analyses/coupled_fig1d/search.py | `python -m analyses.coupled_fig1d.search` |
| coupled_evaluation.py | analyses/coupled_fig1d/evaluation.py | `python -m analyses.coupled_fig1d.evaluation` |
| coupled_judgment.py | analyses/coupled_fig1d/judgment.py | `python -m analyses.coupled_fig1d.judgment` |
| null_comparison.py | analyses/coupled_fig1d/null_comparison.py | `python -m analyses.coupled_fig1d.null_comparison` |
| null_noise_comparison.py | analyses/coupled_fig1d/null_noise_comparison.py | `python -m analyses.coupled_fig1d.null_noise_comparison` |
| coupled_waveforms.py | analyses/coupled_fig1d/waveforms.py | `python -m analyses.coupled_fig1d.waveforms` |
| fig5_data.py | analyses/coupled_fig5/data.py | `python -m analyses.coupled_fig5.data` |
| fig5_coupled_search.py | analyses/coupled_fig5/search.py | `python -m analyses.coupled_fig5.search` |
| fig5_coupled_evaluation.py | analyses/coupled_fig5/evaluation.py | `python -m analyses.coupled_fig5.evaluation` |
| fig5_coupled_judgment.py | analyses/coupled_fig5/judgment.py | `python -m analyses.coupled_fig5.judgment` |
| fig5_coupled_waveforms.py | analyses/coupled_fig5/waveforms.py | `python -m analyses.coupled_fig5.waveforms` |
| ca_readout_state.py | analyses/readout_stage3/state.py | `python -m analyses.readout_stage3.state` |
| ca_readout_judgment.py | analyses/readout_stage3/judgment.py | `python -m analyses.readout_stage3.judgment` |
| prediction_timing.py | analyses/readout_stage3/prediction_timing.py | `python -m analyses.readout_stage3.prediction_timing` |
| optimization_budget_check.py | analyses/search_checks/optimization_budget.py | `python -m analyses.search_checks.optimization_budget` |
| representative_rule_sensitivity.py | analyses/search_checks/representative_rule_sensitivity.py | `python -m analyses.search_checks.representative_rule_sensitivity` |
| representative_rule_comparison.py | analyses/search_checks/representative_rule_comparison.py | `python -m analyses.search_checks.representative_rule_comparison` |
| search_coverage_check.py | analyses/search_checks/coverage.py | `python -m analyses.search_checks.coverage` |
| search_reference_check.py | analyses/search_checks/reference.py | `python -m analyses.search_checks.reference` |
| search_sufficiency_summary.py | analyses/search_checks/sufficiency_summary.py | `python -m analyses.search_checks.sufficiency_summary` |
| search_coverage_waveforms.py | analyses/search_checks/coverage_waveforms.py | `python -m analyses.search_checks.coverage_waveforms` |
| model_structure_figures_en.py | analyses/thesis_figures/model_structure_en.py | `python -m analyses.thesis_figures.model_structure_en` |
| model_architecture_ml.py | analyses/thesis_figures/model_architecture_ml.py | `python -m analyses.thesis_figures.model_architecture_ml` |
| v_waveform_figures_en.py | analyses/thesis_figures/v_waveforms_en.py | `python -m analyses.thesis_figures.v_waveforms_en` |

ルートに残したのは `code_map_tables.py`（道具）だけ。

## 2026-12-10 追記：部品を移した後の記述用スクリプトの本体

| スクリプト（消す前のパス） | 目的 | 結果フォルダ | 取り出し方 |
|---|---|---|---|
| analyses/data_description/beta_scale_check.py（旧 beta_scale_check.py） | 主成分を RMS でそろえたとき、リッジが選ぶ w の罰則 β の範囲（結合モデルの β の目安） | results/2026-12-02/beta_scale_check/ | `git show coupled-64start:beta_scale_check.py` |
| analyses/data_description/concentration_weight_check.py（旧 concentration_weight_check.py） | 4 濃度の J の重み n_c/σ_c² の fold 間の揺れと、10⁻⁹ の基準の候補 | results/2026-12-02/concentration_weight_check/ | `git show coupled-64start:concentration_weight_check.py` |

借りられていた定数・関数は awa_vca/base/timebase.py と awa_vca/record_cv/pc_readout.py に移してある。
