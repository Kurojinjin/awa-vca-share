# コードと結果の地図（2026-12-09 作り直し、2026-12-10 に共通の土台を整理）

コードの依存と、検証の系列ごとの結果の受け渡しをまとめた地図。

- **この文書（手書き）**：層、系列、構造上の注意。
- **`docs/current/code_dependencies.md`（生成物）**：スクリプトごとの import の表、configs が指す結果、実行フォルダの間の参照の全表。`python code_map_tables.py` で作り直す（約 3 秒。読むだけで何も変えない）。スクリプトを足したり実行したりしたら、作り直す。
- **2026-12-10 の整理**：`coupled-4start`・`coupled-64start` の 2 つのブランチを切った後、main から単発の記述・確認・B1 固有のスクリプト 46 本と B1 固有の部品を消し、共通の部品を awa_vca に移した。消したものの一覧と取り出し方は `docs/current/removed_code.md`、方針は `docs/current/common_base_plan.md`・`docs/current/code_retention_plan.md`。以下の流れの中で、消したスクリプトの名前は当時の実行の記録としてそのまま残してある（結果フォルダは変えていない）。
- **2026-12-10 の整理（続き）**：record_cv 系・段階 0.5・段階 A の実行スクリプト 16 本と、それらだけが使うテスト・config を消した（`docs/current/removed_code.md`。凍結コードの sha256 の照合が整理と両立しないため、利用者が案 D を選択）。残るスクリプトは record_cv_splits・v_waveform_figures_en など。
- **2026-12-10 の整理（階層化）**：テストからしか使われなくなった awa_vca の 6 モジュール（ca_power_synthesis・ca_stage_a・coupled_model・record_cv_outer・direct_ca_inner・direct_ca）と config 2 本を消し（`docs/current/removed_code.md`）、awa_vca を層ごとのサブパッケージに分けた（`docs/current/common_base_plan.md` 4 節）。
- **2026-12-10 の整理（analyses/）**：ルートのスクリプト 32 本を `analyses/<系列>/` に分けた（`python -m analyses.<系列>.<名前>`。`docs/current/common_base_plan.md` 5 節）。旧 → 新の対応表は `docs/current/removed_code.md`。t50・山の読み取りの部品は `awa_vca/base/response_timing.py` に移した。以下の「流れ」の行のスクリプトの名前は、当時の実行の記録として旧い名前のまま残してある。
- **旧版**（2026-11-11 作成、12-07 まで追記）：`docs/history/code_map_2026-12-07.md`。11-11 の `scripts/` への移動案（実施していない）と、2026-12-03 に削除したスクリプトの一覧（5 節。コミット 210aa69 から取り出せる）は、こちらにある。

## 1. 層

```
data/source/（実測 678 ファイル、読むだけ。台帳 data/source_manifest.csv）
 ├ data/build_recordings.py       → data/recordings.csv（Fig1D）
 │   └ analyses/splits/fig1d.py   → data/record_cv/（splits.csv、manifest.json）
 └ data/build_fig5_recordings.py  → data/fig5_recordings.csv, fig5_refit_recordings.csv, fig5_no_stimulus.csv
     └ analyses/splits/fig5.py    → data/fig5_record_cv/（splits.csv、manifest.json）

awa_vca/（部品。結果を書くのは check_folder だけ。2026-12-10 に層ごとのサブパッケージに分けた。下の層は上の層を import しない：tests/test_layers.py）
 ├ check_folder, output   awa_vca/ の直下。何も import しない。凍結の manifest にあるので変えない
 ├ base/       data, timebase（時間・濃度の定数、褪色の傾き）, record_load（Fig1D の記録、train の 48 記録）,
 │             ridge_readout（リッジ）, waveform_features（評価の窓と波形の特徴量）, response_timing（t50・山の読み取り）, markdown（REPORT の表。calcium/stage_a_scoring から移した）
 ├ reservoir/  reservoir, single_reservoir
 ├ voltage/    passive_voltage, amplification, stability, delay_models, tandem_readout, filter_readout, metrics（V の評価指標）
 ├ record_cv/  data, objective, scoring, tasks, voltage_fit, pc_readout（主成分の読み出し。objective・scoring を使うのでこの層）
 ├ calcium/    kinetics（ゲート・蓄積・除去・観測フィルタ K）, prior_sensitivity（Ca 系の共通の中心）, data, exp_drive, linear_drive,
 │             stage_a_inputs, stage_a_scoring
 ├ coupled/    update（中心）, direct, voltage_brake, readout_state
 └ figures/    waveforms（波形の図と pyplot。base だけを使う）

analyses/（系列ごとのスクリプト。awa_vca を import してよく、awa_vca は analyses を import しない：tests/test_layers.py。下の系列 A〜H）→ results/YYYY-MM-DD/<検証>/HHMMSS/
 ├ splits/           fig1d, fig5
 ├ data_description/ properties, v_ca_covariation
 ├ v_metric/         checks, checks_fixed_n
 ├ coupled_fig1d/    search, evaluation, judgment, null_comparison, null_noise_comparison, waveforms
 ├ coupled_fig5/     data, search, evaluation, judgment, waveforms
 ├ readout_stage3/   state, judgment, prediction_timing
 ├ search_checks/    optimization_budget, representative_rule_sensitivity, representative_rule_comparison, coverage, reference, sufficiency_summary, reference_fold_comparison, coverage_waveforms
 └ thesis_figures/   model_structure_en, model_architecture_ml, v_waveforms_en
ルートに残す道具：code_map_tables.py
configs/*.json（設定。一部は前段の結果フォルダを指す。生成物の 3 節）
tests/（pytest。環境 RC）
```

## 2. 検証の系列と、結果の受け渡し

→ は「後段が前段の結果フォルダを読む」。日付は 2026 年。太字は、多くの後段が読む結果フォルダ。
受け渡しは、configs、コードに書いたパス、コマンドの引数の 3 通りある。引数で渡したものは、各 REPORT と生成物の 4 節で確かめる。

### A. V の記録単位 CV（11-22〜11-29）

- **流れ**：voltage_numeric_checks（11-22/162807）→ formal_numeric_checks **11-22/200843** → record_cv_inner 11-23/031609 → record_cv_outer_refit 085605 → record_cv_outer_score **11-23/104237** → record_cv_expansion 11-24/233355（inner・outer_refit・outer_score を 20 組。11-25）→ record_cv_expansion_score **11-25/115529** → aggregate 115611・supplement 115746 → figures 140450 → v_conclusion_overview 164253 → v_conclusion_csv_check 11-29/193920
- **波形の図**：v_waveform_comparison 11-27/225718 → v_waveform_figures_en 11-28/012037
- **スクリプト**：analyses/splits/fig1d、analyses/thesis_figures/v_waveforms_en（流れの他のスクリプトは消した）
- **消した（removed_code.md）**：voltage_numeric_checks、record_cv_timing・record_cv_timing_worker、record_cv_inner、record_cv_aggregate、record_cv_outer_refit、record_cv_outer_score、record_cv_expansion、record_cv_expansion_aggregate、v_waveform_comparison、record_cv_expansion_supplement・ledger_report・figures、record_cv_fold_layout、v_conclusion_overview・csv_check。V の評価指標 v_metrics は awa_vca/voltage/metrics.py に移した。

### B. Ca の段階（11-28〜12-01）

- **流れ**：A の **104237**・**115529**（と 20 組の outer_refit）→ ca_prior_sensitivity 11-28/035535・042247 → ca_stage05_decision 054534（configs/ca_bounds*）・ca_recovery_noise_floor 124517 → ca_amplitude_precheck 11-29/201714 → ca_prior_sensitivity_v4 195705・202759・**203639** → ca_stage_a 11-30/**045928**（凍結の段）→ ca_stage_a_score **11-30/180613**（採点の段）
- **後段**：freeze_check、grid_end_split、fold_summary、waveforms、waveforms_grid（12-01）、v_waveforms_heldout、page_data、report_materials、ca_v4_power_checks（203639 を読む）（すべて消した）
- **スクリプト**：なし（部品は awa_vca/calcium/prior_sensitivity.py・stage_a_inputs.py・stage_a_scoring.py に残る。ca_power_synthesis・ca_stage_a・direct_ca・direct_ca_inner は 2026-12-10 に消した）
- **消した（removed_code.md）**：ca_prior_sensitivity、ca_stage05_decision、ca_prior_sensitivity_v4、ca_stage_a、ca_stage_a_score、ca_stage_a_waveforms、ca_plan_v_arm_checks、ca_recovery_noise_floor、ca_amplitude_precheck、ca_v4_power_checks、ca_stage_a_freeze_check・grid_end_split・fold_summary・waveforms_grid・page_data・report_materials、v_waveforms_heldout、図 5 本（ca_stage_a_model_diagrams・model_figure、ca_split_figure、ca_v_arm_figure、ca_stage_a_ca_internals_figure）

### F. データの性質（記述。12-01〜12-02、12-07）

- **流れ**：v_ca_record_covariation 12-01、reservoir_effective_dim 12-01/151347 → pc_readout_reconstruction 12-02、low_concentration_check・concentration_weight_check・noise_floor_check・beta_scale_check（12-02）、data_properties 12-07/080701
- **スクリプト**：analyses/data_description/ の v_ca_covariation、properties（beta_scale_check・concentration_weight_check は 2026-12-10 に消した）
- **消した（removed_code.md）**：v_ca_record_covariation_checks、reservoir_effective_dim、pc_readout_reconstruction、low_concentration_check、noise_floor_check、v_peak_alignment
- **注意**：C〜E の部品だった定数・関数は awa_vca の timebase・record_load・pc_readout に移した（3 節の 1）。

### C. 結合モデル、Fig1D（12-01〜12-04）

- **流れ**：coupled_quick_check 12-01（B の 045928・180613 を読む。本番は未実行）、coupled_stage0_timing 12-02 → coupled_search **12-03/121543** → coupled_evaluation **12-03/231132** → coupled_judgment **12-04/014927** → null_comparison **100038** → null_noise_comparison 195204
- **記述**：coupled_waveforms 12-04/101657、v_drive_decomposition 141129（いずれも 231132 を読む）
- **スクリプト**：analyses/coupled_fig1d/ の search、evaluation、judgment、null_comparison、null_noise_comparison、waveforms（図の部品は awa_vca/figures/waveforms.py）
- **消した（removed_code.md）**：coupled_quick_check、coupled_stage0_timing、v_drive_decomposition

### D. Fig5AB への転移（12-04〜12-05）

- **流れ**：fig5_record_cv_splits（data/fig5_record_cv/）→ fig5_coupled_search 12-04/141606 → fig5_coupled_evaluation 案 A **152645**（C の 121543 の点を流用）・案 B **153303** → fig5_coupled_judgment 154015（C の 014927・100038 を configs で読む）→ coupled_waveforms 12-05/045609
- **スクリプト**：analyses/splits/fig5、analyses/coupled_fig5/ の data（部品）、search、evaluation、judgment、waveforms

### E. 保存した係数での事後の確認（12-04〜12-09）

ほぼすべてが **231132・152645・153303** を、コードに書いたパスで直接読む。

| スクリプト | 結果 | 読む前段（3 本以外） |
|---|---|---|
| readout_stage3/prediction_timing | 12-07/094628 | — |
| readout_stage3/state → readout_stage3/judgment | 12-07/110825〜111833 → 112107・112110 | 014927、100038 |
| search_checks/optimization_budget | 12-08/134723 | — |
| search_checks/representative_rule_sensitivity → representative_rule_comparison | 12-09/093744・104235・104858 → 115346 | 121543、141606、014927、100038、195204、154015 |
| search_checks/coverage（開始点 64）、reference（別系統の参照）→ sufficiency_summary | 12-09/214527・225619、12-10/001203、013511 → 12-10/135212（120221 は関門の逸脱で無効の部分あり）；案 B main の 16 fold の参照 224841 → reference_fold_comparison 225515 | 093744・104235・104858、115346 |
| search_checks/coverage_waveforms | 12-10/coupled_waveforms/144400 | 214527・225619・001203 |

消した（removed_code.md。結果フォルダは残してある）：bound_summary 12-04/195753、chi_zm_sensitivity 200755、h2_peak_checks 12-07/103130、main_reproduction_check（標準出力だけ）、train_side_fit 12-08/094052、ca_filter_removed・ca_filter_removed_views 082717・092600、optimization_budget_followup 140947、coupling_scale_check 12-09/115149、representative_rule_followup 121650。

### G. 構成図（12-03、12-09）

analyses/thesis_figures/ の model_structure_en、model_architecture_ml、figures/v_method/（make_method_figures、make_overview_figure）。日本語の版 model_architecture_figure・model_structure_figures は消した（removed_code.md）。

### H. 旧系列（V の主指標の根拠として残す）

analyses/v_metric/ の checks.py、checks_fixed_n.py（`load_train` は awa_vca/base/record_load.py）。B1 固有の run.py、structure_search_128.py、structure_search_128_collect.py と awa_vca の model・train・evaluate・nested_selection・plot は 2026-12-10 に main から消した（removed_code.md。`git show coupled-64start:<パス>`）。新しい解析からは使わない。

### 道具

code_map_tables.py（この地図の生成物を書く。tests/test_code_map_tables.py）

## 3. 構造上の注意（2026-12-09 に記録。1・2 は 2026-12-10 の整理で解消）

1. **（2026-12-10 に解消）系列 F の記述用スクリプトが本流の部品になっていた。** 定数と小さな計算は `awa_vca/base/timebase.py`（`ALL_C`・`FOUR_INDEX`・`T`・`T_PRE`・`FOUR`・`SPLITS`・`pre_slope`・`spread` など）、Fig1D の読み込みは `awa_vca/base/record_load.py`（`load`・`load_train`）、主成分の読み出しは `awa_vca/record_cv/pc_readout.py`（`reservoir_states`・`features`・`inner_curve`・`betas()`）に移した。v_ca_record_covariation の本体は残し（analyses/data_description/v_ca_covariation）、beta_scale_check・concentration_weight_check の本体は消した。
2. **（2026-12-10 に解消）向きが逆の依存。** v_metrics.py を `awa_vca/voltage/metrics.py` に移した。awa_vca からスクリプト（analyses・ルート）を import するものは無い。
3. **C〜E の本流もスクリプト同士で import し合う。** 部品として使われるのは coupled_fig1d/search（15 本）、coupled_fig1d/judgment（12 本）、coupled_fig5/data（13 本）。本数はテストを除く。これらの定数・関数を変えると、既存の結果の再現が変わりうる。
4. **3 つの結果フォルダが事後の確認の共通の入力になっている。** 231132・152645・153303 がそれで、約 12 本が読む。パスは configs ではなく各スクリプトに直接書いてある。
5. **受け渡しの記録は完全ではない。**
   - 引数で渡した前段は、REPORT に書いたときだけ生成物の 4 節に出る。
   - 4 節は本文での言及も拾うので、「読んだ」とは限らない。
   - 2026-11-17 までの移行前の形（HHMMSS_<名前>/）は対象外。
