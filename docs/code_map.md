# コードと結果の地図（2026-12-09 作り直し）

コードの依存と、検証の系列ごとの結果の受け渡しをまとめた地図。

- **この文書（手書き）**：層、系列、構造上の注意。
- **`docs/code_dependencies.md`（生成物）**：スクリプトごとの import の表、configs が指す結果、実行フォルダの間の参照の全表。`python code_map_tables.py` で作り直す（約 3 秒。読むだけで何も変えない）。スクリプトを足したり実行したりしたら、作り直す。
- **旧版**（2026-11-11 作成、12-07 まで追記）：`docs/history/code_map_2026-12-07.md`。11-11 の `scripts/` への移動案（実施していない）と、2026-12-03 に削除したスクリプトの一覧（5 節。コミット 210aa69 から取り出せる）は、こちらにある。

## 1. 層

```
data/source/（実測 678 ファイル、読むだけ。台帳 data/source_manifest.csv）
 ├ data/build_recordings.py       → data/recordings.csv（Fig1D）
 │   └ record_cv_splits.py        → data/record_cv/（splits.csv、manifest.json）
 └ data/build_fig5_recordings.py  → data/fig5_recordings.csv, fig5_refit_recordings.csv, fig5_no_stimulus.csv
     └ fig5_record_cv_splits.py   → data/fig5_record_cv/（splits.csv、manifest.json）

awa_vca/（部品。結果を書くのは check_folder だけ）
 ├ 基盤     data, reservoir, single_reservoir, calcium, passive_voltage, check_folder, output（凍結。変えない）
 ├ V        voltage_amplification, voltage_stability, voltage_fit, delay_models, tandem_readout, filter_readout
 ├ 記録 CV  record_cv_data, record_cv_objective, record_cv_scoring, record_cv_tasks, record_cv_outer
 ├ Ca       ca_prior_sensitivity（Ca 系の共通の中心）, ca_data, exp_drive, linear_drive, direct_ca, direct_ca_inner,
 │          ca_stage_a, ca_stage_a_inputs, ca_stage_a_scoring, ca_power_synthesis
 ├ 結合     coupled_update（中心）, coupled_direct, coupled_voltage_brake, coupled_readout_state, coupled_model
 └ 旧 B1    model, train, evaluate, nested_selection, plot, waveform_features

ルートのスクリプト（下の系列 A〜H）→ results/YYYY-MM-DD/<検証>/HHMMSS/
configs/*.json（設定。一部は前段の結果フォルダを指す。生成物の 3 節）
tests/（pytest。環境 RC）
```

## 2. 検証の系列と、結果の受け渡し

→ は「後段が前段の結果フォルダを読む」。日付は 2026 年。太字は、多くの後段が読む結果フォルダ。
受け渡しは、configs、コードに書いたパス、コマンドの引数の 3 通りある。引数で渡したものは、各 REPORT と生成物の 4 節で確かめる。

### A. V の記録単位 CV（11-22〜11-29）

- **流れ**：voltage_numeric_checks（11-22/162807）→ formal_numeric_checks **11-22/200843** → record_cv_inner 11-23/031609 → record_cv_outer_refit 085605 → record_cv_outer_score **11-23/104237** → record_cv_expansion 11-24/233355（inner・outer_refit・outer_score を 20 組。11-25）→ record_cv_expansion_score **11-25/115529** → aggregate 115611・supplement 115746 → figures 140450 → v_conclusion_overview 164253 → v_conclusion_csv_check 11-29/193920
- **波形の図**：v_waveform_comparison 11-27/225718 → v_waveform_figures_en 11-28/012037
- **スクリプト**：voltage_numeric_checks、record_cv_timing・record_cv_timing_worker、record_cv_splits、record_cv_inner、record_cv_aggregate、record_cv_outer_refit、record_cv_outer_score、record_cv_expansion、record_cv_expansion_aggregate、record_cv_expansion_supplement、record_cv_expansion_ledger_report、record_cv_expansion_figures、record_cv_fold_layout、v_waveform_comparison、v_waveform_figures_en、v_conclusion_overview、v_conclusion_csv_check、v_metrics（V の指標。awa_vca からも import される）

### B. Ca の段階（11-28〜12-01）

- **流れ**：A の **104237**・**115529**（と 20 組の outer_refit）→ ca_prior_sensitivity 11-28/035535・042247 → ca_stage05_decision 054534（configs/ca_bounds*）・ca_recovery_noise_floor 124517 → ca_amplitude_precheck 11-29/201714 → ca_prior_sensitivity_v4 195705・202759・**203639** → ca_stage_a 11-30/**045928**（凍結の段）→ ca_stage_a_score **11-30/180613**（採点の段）
- **後段**：freeze_check、grid_end_split、fold_summary、waveforms、waveforms_grid（12-01）、v_waveforms_heldout、page_data、report_materials、ca_v4_power_checks（203639 を読む）
- **スクリプト**：ca_plan_v_arm_checks、ca_prior_sensitivity、ca_recovery_noise_floor、ca_stage05_decision、ca_amplitude_precheck、ca_prior_sensitivity_v4、ca_v4_power_checks、ca_stage_a、ca_stage_a_freeze_check、ca_stage_a_score、ca_stage_a_grid_end_split、ca_stage_a_fold_summary、ca_stage_a_waveforms、ca_stage_a_waveforms_grid、v_waveforms_heldout、ca_stage_a_page_data、ca_stage_a_report_materials
- **図**：ca_stage_a_model_diagrams、ca_stage_a_model_figure、ca_split_figure、ca_v_arm_figure、ca_stage_a_ca_internals_figure（いずれも figures/v_method/make_method_figures.py を使う）

### F. データの性質（記述。12-01〜12-02、12-07）

- **流れ**：v_ca_record_covariation 12-01、reservoir_effective_dim 12-01/151347 → pc_readout_reconstruction 12-02、low_concentration_check・concentration_weight_check・noise_floor_check・beta_scale_check（12-02）、data_properties 12-07/080701
- **スクリプト**：v_ca_record_covariation、v_ca_record_covariation_checks、reservoir_effective_dim、pc_readout_reconstruction、low_concentration_check、concentration_weight_check、noise_floor_check、beta_scale_check、data_properties、v_peak_alignment（12-04。C の前段の記述）
- **注意**：この系列のスクリプトが、C〜E の部品になっている（3 節の 1）。

### C. 結合モデル、Fig1D（12-01〜12-04）

- **流れ**：coupled_quick_check 12-01（B の 045928・180613 を読む。本番は未実行）、coupled_stage0_timing 12-02 → coupled_search **12-03/121543** → coupled_evaluation **12-03/231132** → coupled_judgment **12-04/014927** → null_comparison **100038** → null_noise_comparison 195204
- **記述**：coupled_waveforms 12-04/101657、v_drive_decomposition 141129（いずれも 231132 を読む）
- **スクリプト**：coupled_quick_check、coupled_stage0_timing、coupled_search、coupled_evaluation、coupled_judgment、null_comparison、null_noise_comparison、coupled_waveforms、v_drive_decomposition

### D. Fig5AB への転移（12-04〜12-05）

- **流れ**：fig5_record_cv_splits（data/fig5_record_cv/）→ fig5_coupled_search 12-04/141606 → fig5_coupled_evaluation 案 A **152645**（C の 121543 の点を流用）・案 B **153303** → fig5_coupled_judgment 154015（C の 014927・100038 を configs で読む）→ coupled_waveforms 12-05/045609
- **スクリプト**：fig5_record_cv_splits、fig5_data（部品）、fig5_coupled_search、fig5_coupled_evaluation、fig5_coupled_judgment、fig5_coupled_waveforms

### E. 保存した係数での事後の確認（12-04〜12-09）

ほぼすべてが **231132・152645・153303** を、コードに書いたパスで直接読む。

| スクリプト | 結果 | 読む前段（3 本以外） |
|---|---|---|
| bound_summary | 12-04/195753 | — |
| chi_zm_sensitivity | 12-04/200755 | 121543、141606 |
| prediction_timing | 12-07/094628 | — |
| h2_peak_checks | 12-07/103130 | 014927、154015 |
| ca_readout_state → ca_readout_judgment | 12-07/110825〜111833 → 112107・112110 | 014927、100038 |
| main_reproduction_check | （結果フォルダなし。標準出力だけの確認） | — |
| train_side_fit | 12-08/094052 | — |
| ca_filter_removed → ca_filter_removed_views | 12-08/082717 → 092600 | — |
| optimization_budget_check → optimization_budget_followup | 12-08/134723 → 140947 | — |
| coupling_scale_check | 12-09/115149 | — |
| representative_rule_sensitivity → representative_rule_comparison → representative_rule_followup | 12-09/093744・104235・104858 → 115346 → 121650 | 121543、141606、014927、100038、195204、154015 |
| search_coverage_check（開始点 64）、search_reference_check（別系統の参照）→ search_sufficiency_summary | 12-09/214527・225619、12-10/001203、013511 → 12-10/135212（120221 は関門の逸脱で無効の部分あり） | 093744・104235・104858、115346 |
| search_coverage_waveforms | 12-10/coupled_waveforms/144400 | 214527・225619・001203 |

### G. 構成図（12-03、12-09）

model_architecture_figure、model_structure_figures、model_structure_figures_en、model_architecture_ml、figures/v_method/（make_method_figures、make_overview_figure）

### H. 旧系列（テストのためだけに残す）

run.py、structure_search_128.py、structure_search_128_collect.py、metric_checks.py、metric_checks_fixed_n.py。新しい解析からは使わない。

### 道具

code_map_tables.py（この地図の生成物を書く。tests/test_code_map_tables.py）

## 3. 構造上の注意（直していない。2026-12-09 に利用者が「地図にまとめる」案を選んだ）

1. **系列 F の記述用スクリプトが、本流の部品になっている。**
   - beta_scale_check の `ALL_C`・`FOUR_INDEX`・`BETAS`：17 本が import する。
   - concentration_weight_check の `T`・`T_PRE`・`FOUR`・`SPLITS`・`pre_slope`・`spread`：12 本が import する。
   - v_ca_record_covariation の `load` など：11 本が import する。
   - このため、F の 1 本を直すと、C〜E の本評価と事後の確認に響く。直すときは生成物の 1 節で「import されるスクリプト」を先に見る。
2. **向きが逆の依存がある。** awa_vca/record_cv_data・record_cv_objective・record_cv_scoring が、ルートの v_metrics.py を import する。
3. **C〜E の本流もスクリプト同士で import し合う。** 部品として使われるのは coupled_search（15 本）、coupled_judgment（12 本）、fig5_data（13 本）。本数はテストを除く。これらの定数・関数を変えると、既存の結果の再現が変わりうる。
4. **3 つの結果フォルダが事後の確認の共通の入力になっている。** 231132・152645・153303 がそれで、約 12 本が読む。パスは configs ではなく各スクリプトに直接書いてある。
5. **受け渡しの記録は完全ではない。**
   - 引数で渡した前段は、REPORT に書いたときだけ生成物の 4 節に出る。
   - 4 節は本文での言及も拾うので、「読んだ」とは限らない。
   - 2026-11-17 までの移行前の形（HHMMSS_<名前>/）は対象外。
