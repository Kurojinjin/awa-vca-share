# どのコードを main に残すか（議論用の案 第 1 版、2026-12-10）

- 読み手：利用者（残す範囲を決めるため）。まだ何も消していない。
- 前提（利用者の合意、2026-12-10）：先に記録のブランチ `coupled-4start`・`coupled-64start` を切り、整理は main で後から行う（docs/current/common_base_plan.md）。

## 1. 現状：何のためのコードか分からない状態になっている

- ルートのスクリプトは 96 本。README の表に説明があるのは 40 本で、残りの 56 本は docstring を開かないと目的が分からない。
- 96 本のうち、ほかのスクリプトに import されない末端は約 60 本。そのうち多くは、1 回だけ回した記述・図・critic への追加の確認で、結果は results に保存済み。
- 系列は 8 つ（code_map の A〜H）あり、V の段・Ca の段・結合モデルが同じ階層に並んでいる。

## 2. 残す・消すの基準（案）

ブランチを切った後は、main から消してもコードは失われない（ブランチと履歴から取り出せる）。このため、main に置く基準を「今後、回し直す・読む・import する見込みがあるか」にする。

**main に残す**（どれか 1 つに当たる）
1. 部品：残すスクリプトか awa_vca に import される（整理で awa_vca に移すものを含む）。
2. 修論の主張の結果を作り直すための本流：探索 → 本評価 → 判定と、その入力の分割表。
3. これから使う：EGL-19 の計画、修論の図の作り直し。
4. 道具とテスト：残すコードのテスト、code_map_tables。

**main から消す**（すべてに当たる）
- 末端（import されない）。
- 結果が results に保存済みで、記述・図・確認・資料作りのための単発の実行。
- 修論の図として作り直す予定が無い。

**消すときの約束**
- 消したスクリプトの一覧を docs/current/removed_code.md に残す。中身は、名前、目的 1 行、出した結果フォルダ、取り出し方（`git show coupled-64start:<名前>`）。結果の REPORT や config.json がスクリプト名を書いていても、ここから辿れる。
- results・data・凍結の manifest は変えない。消すのはコードとテストだけ。
- 消したスクリプトだけが使っていたテストも消す。

## 3. 分類の案（96 本）

### 3.1 残す（本流と部品、約 30 本）

| 系列 | スクリプト |
|---|---|
| 分割表 | record_cv_splits、fig5_record_cv_splits |
| 結合モデル（Fig1D） | coupled_search、coupled_evaluation、coupled_judgment、null_comparison、null_noise_comparison、coupled_waveforms |
| 結合モデル（Fig5AB） | fig5_coupled_search、fig5_coupled_evaluation、fig5_coupled_judgment、fig5_coupled_waveforms、fig5_data（awa_vca へ） |
| 探索の確認（開始点 64） | search_coverage_check、search_reference_check、search_sufficiency_summary、search_coverage_waveforms |
| 代表解の選び方 | representative_rule_sensitivity、representative_rule_comparison |
| 段階 3（Ca の読み出し元） | ca_readout_state、ca_readout_judgment |
| 部品として借りているもの | beta_scale_check・concentration_weight_check・v_ca_record_covariation（定数と load を awa_vca へ移した後、本体を残すかは 3.3）、v_metrics（awa_vca へ）、prediction_timing（4 本が import） |
| 第 1 段（データの性質） | data_properties |
| 修論の図 | model_architecture_ml、model_structure_figures_en、v_waveform_figures_en |
| 道具 | code_map_tables |

### 3.2 消す候補（単発の記述・確認・資料作り、約 40 本）

| 系列 | スクリプト |
|---|---|
| Ca 段階 A の図・資料 | ca_split_figure、ca_stage_a_ca_internals_figure、ca_stage_a_model_diagrams、ca_stage_a_model_figure、ca_stage_a_page_data、ca_stage_a_report_materials、ca_stage_a_fold_summary、ca_stage_a_grid_end_split、ca_stage_a_freeze_check、ca_stage_a_waveforms_grid、ca_v_arm_figure |
| Ca 段階 0.5 の確認 | ca_amplitude_precheck、ca_recovery_noise_floor、ca_v4_power_checks、ca_plan_v_arm_checks |
| 結合モデルの事後の確認 | bound_summary、chi_zm_sensitivity、h2_peak_checks、v_drive_decomposition、v_peak_alignment、coupling_scale_check、train_side_fit、ca_filter_removed、ca_filter_removed_views、optimization_budget_followup、representative_rule_followup、main_reproduction_check |
| 結合モデルの準備 | coupled_quick_check、coupled_stage0_timing、low_concentration_check、noise_floor_check |
| V の記述・資料 | v_conclusion_overview、v_conclusion_csv_check、v_waveforms_heldout、v_ca_record_covariation_checks、record_cv_fold_layout、record_cv_expansion_figures、record_cv_expansion_ledger_report、record_cv_expansion_supplement |
| 日本語の構成図（英語版がある） | model_architecture_figure、model_structure_figures |
| リザバーの縮約 | reservoir_effective_dim、pc_readout_reconstruction |

### 3.3 決めてほしいもの（系列ごと）

| 系列 | スクリプト | 論点 |
|---|---|---|
| V の記録単位 CV（系列 A） | record_cv_inner、record_cv_aggregate、record_cv_timing、record_cv_timing_worker、record_cv_outer_refit、record_cv_outer_score、record_cv_expansion、record_cv_expansion_aggregate、v_waveform_comparison、voltage_numeric_checks | 修論の V の結果を作った本流。回し直す見込みが無ければ消せるが、修論の方法の章で参照する |
| Ca 段階 0.5・A（系列 B） | ca_prior_sensitivity、ca_prior_sensitivity_v4、ca_stage05_decision、ca_stage_a、ca_stage_a_score、ca_stage_a_waveforms | 同上（Ca の段の本流）。ca_prior_sensitivity は結合モデルの部品にもなっている（ca_prior_sensitivity_v4・coupled_quick_check 経由） |
| 旧 B1・構造探索（系列 H） | run.py、structure_search_128、structure_search_128_collect、metric_checks、metric_checks_fixed_n | run.py は凍結の manifest に入っていて、CLAUDE.md は「移行前の形のまま使う」としている。消すなら CLAUDE.md の規則の変更になる |
| 最適化の量の確認 | optimization_budget_check | 3 本が import する。開始点 64 の確認の前段 |
| 定数を貸しているスクリプトの本体 | beta_scale_check、concentration_weight_check、v_ca_record_covariation | 定数・関数を awa_vca に移した後は、本体は単発の確認（β の範囲、重みの揺れ、V と Ca の対応）。v_ca_record_covariation は第 1 段の結果 |

## 4. 文書（docs/ の約 80 本）について

- 消さない：REPORT・handoff・計画が根拠として引いているため。
- 案：終わった系列の計画・下書き・critic の材料を docs/history/ に移し、docs/ の直下は、今の計画と、修論で引くもの（research、handoff、existing_evaluation_synthesis、仕様書、code_map など）だけにする。
  - 移すとリンクが変わるので、移す前に参照を grep で数え、参照している文書のパスも直す。results の中の REPORT は直さない（docs/history/ の索引から辿る）。
- この扱いは、コードの整理の後に別に決める。

## 5. 決めてほしい点

1. 2 節の基準（main に置くのは「今後、回し直す・読む・import する見込みがあるもの」）でよいか。
2. 3.2 の消す候補で、残したいものはあるか。
3. 3.3 の系列ごとの扱い（特に、V と Ca の段の本流と、run.py などの系列 H）。
4. 文書の整理（4 節）を、コードの整理の後に行うか。

## 6. 波形の図のモジュール（利用者の希望、2026-12-10。案）

今は、観測と予測の波形を並べる図が 10 本ほどのスクリプトに分かれて書かれている。共通にできるのは次の 3 つ。

| 処理 | 今ある場所 |
|---|---|
| fold ごとの観測・学習平均・予測を (folds, 濃度, 600) にそろえる | coupled_waveforms.train_means、v_waveform_comparison、ca_stage_a_waveforms、ca_filter_removed、train_side_fit |
| fold の中央値と 10〜90 % の幅（または fold の線の重ね描き、平均） | coupled_waveforms.fold_summary、ca_filter_removed_views、prediction_timing、optimization_budget_check |
| 段 = モデル、列 = 濃度の格子（縦軸をそろえる、凡例、題、保存） | coupled_waveforms.draw（fig5_coupled_judgment・fig5_coupled_waveforms・search_coverage_waveforms が借りる）、v_waveform_figures_en、ca_stage_a_waveforms_grid、awa_vca/plot.observed_vs_predicted |

案：`awa_vca/waveform_figures.py` に、上の 3 つを短い関数で置く（集める → 要約する → 描く。登録の仕組みやモードの引数は作らない）。
- 残すスクリプト（coupled_waveforms、fig5_coupled_waveforms、search_coverage_waveforms、v_waveform_figures_en）はこのモジュールを使う形に書き換える。消すスクリプトは書き換えない（ブランチに残る）。
- matplotlib の準備（awa_vca/plot._pyplot、7 本が使う）もこのモジュールに移し、B1 の plot.py から切り離す。
- 確認：書き換えの前後で、同じ入力から作った PNG が画素単位で一致すること（一致しない場合は、差の場所を見て報告する）。

## 7. B1 と構造探索（系列 H）の中身

| スクリプト | 中身 | 結果 | 今も使われているところ |
|---|---|---|---|
| run.py | B1（固定リザバー → V の線形読み出し → ゲート → Ca の蓄積）を 1 回学習して評価する | 2026-11-13 まで（移行前の形の結果フォルダ） | `load_config`・`check_source_hashes` を structure_search_128 と tests/test_model.py が import |
| structure_search_128.py | 128 ノードのリザバーで、構造（T128・S256 など）・探索範囲・最適化方法を入れ子の濃度 LOCO で選ぶ | 11-11/153312、外側の評価 11-12/011325。結論は docs/voltage/structure_search_128_conclusion.md（「4 fold 中 3 fold で小さいが例外がある」まで、構造の採用は未承認） | `load_train` を metric_checks・metric_checks_fixed_n・tests/test_v_metrics.py が import |
| structure_search_128_collect.py | 上の結果の集約 | 同上 | なし |
| metric_checks.py・metric_checks_fixed_n.py | V の評価指標の候補の確認（合成と train 48 記録）。主指標 N0 を決めた根拠 | 11-12/040117 ほか | tests/test_v_metrics.py |
| awa_vca/model・evaluate | B1 の式と評価の窓 | — | evaluate の窓を waveform_features が使う |
| awa_vca/train | B1 の学習。ただし中のリッジの部品（design_matrix・ridge_svd・gram_terms・solve_readout）は、V の記録単位 CV と Ca の段の本流（record_cv_objective・ca_stage_a・direct_ca・direct_ca_inner・nested_selection）が使う | — | 本流の部品 |
| awa_vca/nested_selection | 構造探索の入れ子の選択 | — | structure_search_128 だけ |
| awa_vca/plot | B1 の図。`_pyplot` を図のスクリプト 7 本が使う | — | 6 節で移す |

読み：系列 H のスクリプトそのものは前の枠組み（B1、research.md の「前の枠組み」）の記録で、回し直す見込みは低い。ただし 3 か所が今の本流につながっている：(1) train のリッジの部品、(2) evaluate の窓（waveform_features 経由）、(3) plot._pyplot。整理では、この 3 つを awa_vca の共通の部品（リッジの読み出し、時間の窓、図の準備）に移し、B1 固有の部分（model、train の段階 B、run、structure_search_128、nested_selection、collect）と切り離す。そのうえで B1 固有の部分を消すかを決める。run.py を消す場合は、CLAUDE.md の「run.py と output.py は移行前の形のまま使う」の変更になる（output.py は残す）。

## 8. 定数を貸している記述用スクリプトの中身

| スクリプト | 中身（単発の確認） | 結果 | 借りられているもの |
|---|---|---|---|
| beta_scale_check.py | 主成分を RMS でそろえたとき、リッジが選ぶ w の罰則 β の範囲。結合モデルの β を 1 つに固定する目安（2026-12-02） | 12-02 | `ALL_C`（5 濃度の並び）・`FOUR_INDEX`（17 本）、`BETAS`（β の格子。import の時に configs/record_cv_outer.json を読む）、`features`・`inner_curve`（主成分の作り方、各 1 本） |
| concentration_weight_check.py | 4 濃度の J の重み n_c/σ_c² の fold 間の揺れと、10⁻⁹ の基準の候補（2026-12-02） | 12-02 | `T`・`T_PRE`・`WINDOW`・`FOUR`・`SPLITS`（時間と濃度の定数）、`pre_slope`（褪色の傾き）・`rms`・`spread`（12 本） |
| v_ca_record_covariation.py | V と Ca の記録ごとの対応（相関、遅れ）。第 1 段のデータの記述（12-07） | 12-07 の 2 つ | `load`（Fig1D・N2 の 64 記録を読み、刺激前の平均を引く。10⁻⁷ を含むので、使う側で除いている）・`PRE`（11 本） |

読み：3 本とも、本体は終わった単発の確認で、借りられているのは「時間・濃度の定数」「記録の読み込み」「褪色の傾きなどの小さな計算」「主成分の作り方」だけ。これらを awa_vca に移せば、本体は 3.2 の消す候補と同じ扱いにできる。ただし v_ca_record_covariation は第 1 段（データの性質）の結果を出したスクリプトなので、修論で引くなら残す。

## 9. 利用者の判断（2026-12-10）

- 順番：記録のブランチを先に切り、整理は main で後から（docs/current/common_base_plan.md 1 節）。実施済み：`coupled-4start` = fe85d1ff（開始点 4 の評価と 12-09 の代表解の選び方の確認まで）、`coupled-64start` = 07619931（開始点 64 の確認まで）。会話での呼び名との対応は Ver.1 = coupled-4start、Ver.2 = coupled-64start。
- 波形の図のモジュール（6 節）：案のとおり `awa_vca/waveform_figures.py` を作る。
- B1 固有のもの（7 節）：消す。共通の部品（train のリッジの部品、evaluate の時間の窓、plot._pyplot）は先に awa_vca の共通の場所へ移す。
- v_ca_record_covariation の本体（8 節）：残す（第 1 段の結果）。
- 3.2 の消す候補：すべて消す（利用者、2026-12-10）。
- 未決：3.3 の V の記録単位 CV と Ca の段の本流、metric_checks・metric_checks_fixed_n（V の主指標 N0 の根拠。structure_search_128.load_train を借りている）、optimization_budget_check、文書の整理（4 節）。
- 3.3 の V の記録単位 CV と Ca の段の本流（2026-12-10、利用者が案 D を選んだ）：実行スクリプトは main から消す。理由：照合済みのコードでしか走らない仕組みで、照合済みのコードはブランチ coupled-4start・coupled-64start にある。main の本流はこれらを import していない。消す：record_cv_inner、record_cv_aggregate、record_cv_timing、record_cv_timing_worker、record_cv_outer_refit、record_cv_outer_score、record_cv_expansion、record_cv_expansion_aggregate、v_waveform_comparison、voltage_numeric_checks、ca_prior_sensitivity、ca_prior_sensitivity_v4、ca_stage05_decision、ca_stage_a、ca_stage_a_score、ca_stage_a_waveforms と、それらだけを試すテスト。残す：record_cv_splits（data/record_cv/splits.csv を作る）、v_waveform_figures_en（修論の図）。metric_checks・metric_checks_fixed_n・optimization_budget_check は残す。
