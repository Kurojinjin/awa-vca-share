# コードの依存と、実行フォルダの参照（生成物）

`python code_map_tables.py` が 2026-12-11 13:20（JST）に書いた。手で直さない。読み方と系列の地図は `docs/current/code_map.md`。

## 1. analyses/ のスクリプトと、ルートの道具

「import される」が — のものは末端（ほかのスクリプトの部品になっていない）。

| スクリプト | import するスクリプト | import する awa_vca | import されるスクリプト | テスト | 文字列に書いたパス |
|---|---|---|---|---|---|
| coupled_fig1d/evaluation.py | coupled_fig1d/search.py | base/data, base/markdown, check_folder | coupled_fig5/evaluation.py<br>search_checks/coverage.py<br>search_checks/representative_rule_sensitivity.py | — | — |
| coupled_fig1d/judgment.py | coupled_fig1d/search.py | base/data, base/markdown, base/record_load, base/timebase, calcium/prior_sensitivity, check_folder, coupled/direct, coupled/update, record_cv/data, record_cv/objective, record_cv/scoring | coupled_fig1d/null_comparison.py<br>coupled_fig1d/null_noise_comparison.py<br>coupled_fig1d/waveforms.py<br>coupled_fig5/data.py<br>coupled_fig5/judgment.py<br>coupled_fig5/waveforms.py<br>readout_stage3/judgment.py<br>readout_stage3/prediction_timing.py<br>search_checks/coverage.py<br>search_checks/coverage_waveforms.py<br>search_checks/representative_rule_comparison.py<br>search_checks/residual_waveforms.py<br>search_checks/sufficiency_summary.py | test_coupled_judgment.py | — |
| coupled_fig1d/null_comparison.py | coupled_fig1d/judgment.py<br>coupled_fig1d/search.py | base/data, base/markdown, base/timebase, check_folder, record_cv/scoring | coupled_fig1d/null_noise_comparison.py<br>coupled_fig5/judgment.py<br>search_checks/representative_rule_comparison.py<br>search_checks/sufficiency_summary.py | test_null_comparison.py | configs/coupled_judgment.json（判定の基準を共有する |
| coupled_fig1d/null_noise_comparison.py | coupled_fig1d/judgment.py<br>coupled_fig1d/null_comparison.py<br>coupled_fig1d/search.py<br>coupled_fig5/data.py | base/data, base/markdown, base/timebase, check_folder, record_cv/data | search_checks/representative_rule_comparison.py<br>search_checks/sufficiency_summary.py | test_null_noise.py | configs/coupled_judgment.json<br>configs/fig5_coupled_judgment.json<br>results/2026-12-03/coupled_evaluation/231132<br>results/2026-12-04/fig5_coupled_evaluation/152645<br>results/2026-12-04/fig5_coupled_evaluation/153303 |
| coupled_fig1d/search.py | — | base/data, base/markdown, base/record_load, base/timebase, calcium/prior_sensitivity, check_folder, coupled/direct, coupled/update, coupled/voltage_brake, record_cv/data, record_cv/objective, record_cv/pc_readout, record_cv/scoring, reservoir/single_reservoir, voltage/filter_readout, voltage/tandem_readout | coupled_fig1d/evaluation.py<br>coupled_fig1d/judgment.py<br>coupled_fig1d/null_comparison.py<br>coupled_fig1d/null_noise_comparison.py<br>coupled_fig5/data.py<br>coupled_fig5/evaluation.py<br>coupled_fig5/judgment.py<br>coupled_fig5/search.py<br>readout_stage3/state.py<br>search_checks/coverage.py<br>search_checks/optimization_budget.py<br>search_checks/reference.py | test_coupled_judgment.py<br>test_coupled_leakage.py<br>test_fig5_coupled.py<br>test_null_noise.py<br>test_residual_waveforms.py | configs/record_cv_outer.json |
| coupled_fig1d/waveforms.py | coupled_fig1d/judgment.py | base/data, check_folder, figures/waveforms | — | — | — |
| coupled_fig5/data.py | coupled_fig1d/judgment.py<br>coupled_fig1d/search.py<br>splits/fig5.py | base/data, base/timebase, record_cv/data, record_cv/objective | coupled_fig1d/null_noise_comparison.py<br>coupled_fig5/evaluation.py<br>coupled_fig5/judgment.py<br>coupled_fig5/search.py<br>coupled_fig5/waveforms.py<br>data_description/properties.py<br>readout_stage3/judgment.py<br>readout_stage3/state.py<br>search_checks/coverage.py<br>search_checks/coverage_waveforms.py<br>search_checks/optimization_budget.py | test_fig5_coupled.py | data/source_manifest.csv |
| coupled_fig5/evaluation.py | coupled_fig1d/evaluation.py<br>coupled_fig1d/search.py<br>coupled_fig5/data.py | base/data, base/markdown, check_folder | search_checks/coverage.py<br>search_checks/representative_rule_sensitivity.py | test_fig5_coupled.py | — |
| coupled_fig5/judgment.py | coupled_fig1d/judgment.py<br>coupled_fig1d/null_comparison.py<br>coupled_fig1d/search.py<br>coupled_fig5/data.py | base/data, base/markdown, base/timebase, calcium/prior_sensitivity, check_folder, figures/waveforms | coupled_fig5/waveforms.py<br>search_checks/coverage_waveforms.py<br>search_checks/representative_rule_comparison.py<br>search_checks/sufficiency_summary.py | test_fig5_coupled.py | — |
| coupled_fig5/search.py | coupled_fig1d/search.py<br>coupled_fig5/data.py | base/data, base/markdown, check_folder | — | test_fig5_coupled.py | — |
| coupled_fig5/waveforms.py | coupled_fig1d/judgment.py<br>coupled_fig5/data.py<br>coupled_fig5/judgment.py | base/data, check_folder, figures/waveforms | — | — | configs/fig5_coupled_judgment.json<br>results/2026-12-04/fig5_coupled_evaluation/152645<br>results/2026-12-04/fig5_coupled_evaluation/153303 |
| data_description/properties.py | coupled_fig5/data.py | base/data, base/markdown, base/record_load, base/response_timing, check_folder | — | test_data_properties.py | data/fig5_refit_recordings.csv<br>data/recordings.csv |
| data_description/v_ca_covariation.py | — | base/data, base/markdown, base/record_load, base/waveform_features, check_folder | — | — | — |
| readout_stage3/judgment.py | coupled_fig1d/judgment.py<br>coupled_fig5/data.py<br>readout_stage3/prediction_timing.py<br>readout_stage3/state.py | base/data, base/markdown, base/timebase, check_folder | — | test_ca_readout_judgment.py | configs/coupled_judgment.json<br>configs/fig5_coupled_judgment.json |
| readout_stage3/prediction_timing.py | coupled_fig1d/judgment.py | base/data, base/markdown, base/response_timing, base/timebase, check_folder | readout_stage3/judgment.py<br>search_checks/optimization_budget.py | test_prediction_timing.py | configs/coupled_judgment.json<br>configs/fig5_coupled_judgment.json<br>results/2026-12-03/coupled_evaluation/231132<br>results/2026-12-04/fig5_coupled_evaluation/152645<br>results/2026-12-04/fig5_coupled_evaluation/153303 |
| readout_stage3/state.py | coupled_fig1d/search.py<br>coupled_fig5/data.py | base/data, base/markdown, base/timebase, check_folder, coupled/readout_state | readout_stage3/judgment.py | — | results/2026-12-03/coupled_evaluation/231132<br>results/2026-12-04/fig5_coupled_evaluation/153303 |
| search_checks/coverage.py | coupled_fig1d/evaluation.py<br>coupled_fig1d/judgment.py<br>coupled_fig1d/search.py<br>coupled_fig5/data.py<br>coupled_fig5/evaluation.py<br>search_checks/optimization_budget.py<br>search_checks/representative_rule_sensitivity.py | base/data, base/markdown, calcium/prior_sensitivity, check_folder, coupled/update | search_checks/reference.py<br>search_checks/sufficiency_summary.py | — | configs/coupled_evaluation.json<br>configs/coupled_judgment.json<br>configs/fig5_coupled_evaluation.json<br>results/2026-12-03/coupled_search/121543<br>results/2026-12-04/fig5_coupled_search/141606<br>results/2026-12-09/representative_rule_sensitivity/093744<br>results/2026-12-09/representative_rule_sensitivity/104235<br>results/2026-12-09/representative_rule_sensitivity/104858 |
| search_checks/coverage_waveforms.py | coupled_fig1d/judgment.py<br>coupled_fig5/data.py<br>coupled_fig5/judgment.py | base/data, check_folder, figures/waveforms | search_checks/residual_waveforms.py | — | configs/coupled_judgment.json<br>configs/fig5_coupled_judgment.json<br>results/2026-12-04/coupled_waveforms/101657<br>results/2026-12-05/coupled_waveforms/045609/case_a<br>results/2026-12-05/coupled_waveforms/045609/case_b<br>results/2026-12-09/search_coverage_check/214527<br>results/2026-12-09/search_coverage_check/225619<br>results/2026-12-10/search_coverage_check/001203 |
| search_checks/optimization_budget.py | coupled_fig1d/search.py<br>coupled_fig5/data.py<br>readout_stage3/prediction_timing.py | base/data, base/markdown, base/response_timing, base/timebase, calcium/prior_sensitivity, check_folder, coupled/update | search_checks/coverage.py<br>search_checks/reference.py | test_optimization_budget_check.py | results/2026-12-03/coupled_evaluation/231132<br>results/2026-12-04/fig5_coupled_evaluation/153303 |
| search_checks/reference.py | coupled_fig1d/search.py<br>search_checks/coverage.py<br>search_checks/optimization_budget.py | base/data, base/markdown, calcium/prior_sensitivity, check_folder, coupled/direct, coupled/update, coupled/voltage_brake | — | — | — |
| search_checks/reference_fold_comparison.py | — | base/data, base/markdown, check_folder | — | — | — |
| search_checks/representative_rule_comparison.py | coupled_fig1d/judgment.py<br>coupled_fig1d/null_comparison.py<br>coupled_fig1d/null_noise_comparison.py<br>coupled_fig5/judgment.py | base/markdown, check_folder | search_checks/sufficiency_summary.py | — | configs/coupled_judgment.json<br>configs/fig5_coupled_judgment.json<br>results/2026-12-03/coupled_evaluation/231132<br>results/2026-12-04/coupled_judgment/014927<br>results/2026-12-04/fig5_coupled_evaluation/152645<br>results/2026-12-04/fig5_coupled_evaluation/153303<br>results/2026-12-04/fig5_coupled_judgment/154015/case_a<br>results/2026-12-04/fig5_coupled_judgment/154015/case_b<br>results/2026-12-04/null_comparison/100038<br>results/2026-12-04/null_noise_comparison/195204 |
| search_checks/representative_rule_sensitivity.py | coupled_fig1d/evaluation.py<br>coupled_fig5/evaluation.py | check_folder, coupled/update | search_checks/coverage.py | — | results/2026-12-03/coupled_evaluation/231132<br>results/2026-12-04/fig5_coupled_evaluation/152645<br>results/2026-12-04/fig5_coupled_evaluation/153303 |
| search_checks/residual_waveforms.py | coupled_fig1d/judgment.py<br>search_checks/coverage_waveforms.py | base/data, base/timebase, check_folder, figures/waveforms | — | test_residual_waveforms.py | — |
| search_checks/sufficiency_summary.py | coupled_fig1d/judgment.py<br>coupled_fig1d/null_comparison.py<br>coupled_fig1d/null_noise_comparison.py<br>coupled_fig5/judgment.py<br>search_checks/coverage.py<br>search_checks/representative_rule_comparison.py | base/data, base/markdown, check_folder | — | test_search_sufficiency.py | configs/coupled_judgment.json<br>configs/fig5_coupled_judgment.json<br>results/2026-12-09/representative_rule_comparison/115346 |
| splits/fig1d.py | — | base/data, check_folder, record_cv/data | — | record_cv_fixtures.py<br>test_record_cv_splits.py | data/record_cv<br>data/recordings.csv |
| splits/fig5.py | — | base/data, check_folder, record_cv/data | coupled_fig5/data.py | — | data/fig5_record_cv<br>data/fig5_refit_recordings.csv |
| thesis_figures/model_architecture_ml.py | — | check_folder, figures/waveforms | — | — | — |
| thesis_figures/model_structure_en.py | — | check_folder, figures/waveforms | — | — | — |
| thesis_figures/v_waveforms_en.py | — | base/data, check_folder | — | — | figures/v_method/make_method_figures.py<br>results/2026-11-27/v_waveform_comparison/225718 |
| v_metric/checks.py | — | base/data, base/record_load, figures/waveforms, output, voltage/metrics | v_metric/checks_fixed_n.py | test_v_metrics.py | — |
| v_metric/checks_fixed_n.py | v_metric/checks.py | base/data, base/record_load, output, voltage/metrics | — | test_v_metrics.py | — |
| code_map_tables.py | — | — | — | test_code_map_tables.py | configs/*.json<br>results/20\d\d-\d\d-\d\d/\d{6}_[A-Za-z0-9_]+<br>results/YYYY-MM-DD/<検証>/HHMMSS/ |

## 2. awa_vca/

| モジュール | import するもの | import されるスクリプトの数 | import する analyses のスクリプト | テスト |
|---|---|---|---|---|
| base/data | — | 28（awa_vca 内 14） | coupled_fig1d/evaluation.py, coupled_fig1d/judgment.py, coupled_fig1d/null_comparison.py, coupled_fig1d/null_noise_comparison.py, coupled_fig1d/search.py, coupled_fig1d/waveforms.py, coupled_fig5/data.py, coupled_fig5/evaluation.py, coupled_fig5/judgment.py, coupled_fig5/search.py, coupled_fig5/waveforms.py, data_description/properties.py, data_description/v_ca_covariation.py, readout_stage3/judgment.py, readout_stage3/prediction_timing.py, readout_stage3/state.py, search_checks/coverage.py, search_checks/coverage_waveforms.py, search_checks/optimization_budget.py, search_checks/reference.py, search_checks/reference_fold_comparison.py, search_checks/residual_waveforms.py, search_checks/sufficiency_summary.py, splits/fig1d.py, splits/fig5.py, thesis_figures/v_waveforms_en.py, v_metric/checks.py, v_metric/checks_fixed_n.py | record_cv_fixtures.py, test_ca_prior_sensitivity.py, test_ca_stage_a.py, test_coupled_leakage.py, test_data_calcium.py, test_record_cv_splits.py |
| base/markdown | — | 19（awa_vca 内 0） | coupled_fig1d/evaluation.py, coupled_fig1d/judgment.py, coupled_fig1d/null_comparison.py, coupled_fig1d/null_noise_comparison.py, coupled_fig1d/search.py, coupled_fig5/evaluation.py, coupled_fig5/judgment.py, coupled_fig5/search.py, data_description/properties.py, data_description/v_ca_covariation.py, readout_stage3/judgment.py, readout_stage3/prediction_timing.py, readout_stage3/state.py, search_checks/coverage.py, search_checks/optimization_budget.py, search_checks/reference.py, search_checks/reference_fold_comparison.py, search_checks/representative_rule_comparison.py, search_checks/sufficiency_summary.py | — |
| base/record_load | base/data, base/timebase | 6（awa_vca 内 0） | coupled_fig1d/judgment.py, coupled_fig1d/search.py, data_description/properties.py, data_description/v_ca_covariation.py, v_metric/checks.py, v_metric/checks_fixed_n.py | test_v_metrics.py |
| base/response_timing | base/data | 3（awa_vca 内 0） | data_description/properties.py, readout_stage3/prediction_timing.py, search_checks/optimization_budget.py | — |
| base/ridge_readout | — | 0（awa_vca 内 1） | — | test_ridge_readout.py, test_v_metrics.py |
| base/timebase | base/data | 11（awa_vca 内 3） | coupled_fig1d/judgment.py, coupled_fig1d/null_comparison.py, coupled_fig1d/null_noise_comparison.py, coupled_fig1d/search.py, coupled_fig5/data.py, coupled_fig5/judgment.py, readout_stage3/judgment.py, readout_stage3/prediction_timing.py, readout_stage3/state.py, search_checks/optimization_budget.py, search_checks/residual_waveforms.py | test_coupled_judgment.py, test_coupled_leakage.py, test_residual_waveforms.py |
| base/waveform_features | base/data | 1（awa_vca 内 0） | data_description/v_ca_covariation.py | — |
| calcium/data | base/data, record_cv/data | 0（awa_vca 内 2） | — | test_ca_prior_sensitivity.py, test_ca_stage_a.py |
| calcium/exp_drive | base/data, calcium/kinetics | 0（awa_vca 内 1） | — | — |
| calcium/kinetics | — | 0（awa_vca 内 3） | — | test_data_calcium.py |
| calcium/linear_drive | base/data, calcium/kinetics | 0（awa_vca 内 1） | — | test_ca_prior_sensitivity.py |
| calcium/prior_sensitivity | base/data, calcium/exp_drive, calcium/kinetics, calcium/linear_drive | 6（awa_vca 内 6） | coupled_fig1d/judgment.py, coupled_fig1d/search.py, coupled_fig5/judgment.py, search_checks/coverage.py, search_checks/optimization_budget.py, search_checks/reference.py | test_ca_prior_sensitivity.py, test_ca_stage_a.py, test_coupled_controls.py, test_coupled_judgment.py, test_coupled_update.py, test_optimization_budget_check.py |
| calcium/stage_a_inputs | base/data, calcium/data, calcium/prior_sensitivity, record_cv/data, record_cv/scoring, record_cv/tasks | 0（awa_vca 内 1） | — | test_ca_stage_a.py |
| calcium/stage_a_scoring | calcium/data, calcium/prior_sensitivity, calcium/stage_a_inputs, record_cv/data, record_cv/scoring | 0（awa_vca 内 0） | — | test_ca_stage_a.py |
| check_folder | — | 29（awa_vca 内 0） | coupled_fig1d/evaluation.py, coupled_fig1d/judgment.py, coupled_fig1d/null_comparison.py, coupled_fig1d/null_noise_comparison.py, coupled_fig1d/search.py, coupled_fig1d/waveforms.py, coupled_fig5/evaluation.py, coupled_fig5/judgment.py, coupled_fig5/search.py, coupled_fig5/waveforms.py, data_description/properties.py, data_description/v_ca_covariation.py, readout_stage3/judgment.py, readout_stage3/prediction_timing.py, readout_stage3/state.py, search_checks/coverage.py, search_checks/coverage_waveforms.py, search_checks/optimization_budget.py, search_checks/reference.py, search_checks/reference_fold_comparison.py, search_checks/representative_rule_comparison.py, search_checks/representative_rule_sensitivity.py, search_checks/residual_waveforms.py, search_checks/sufficiency_summary.py, splits/fig1d.py, splits/fig5.py, thesis_figures/model_architecture_ml.py, thesis_figures/model_structure_en.py, thesis_figures/v_waveforms_en.py | test_check_folder.py, test_record_cv_inner.py |
| coupled/direct | calcium/prior_sensitivity, coupled/update | 3（awa_vca 内 0） | coupled_fig1d/judgment.py, coupled_fig1d/search.py, search_checks/reference.py | test_coupled_controls.py, test_coupled_judgment.py |
| coupled/readout_state | calcium/prior_sensitivity, coupled/update, voltage/passive_voltage | 1（awa_vca 内 0） | readout_stage3/state.py | test_coupled_readout_state.py |
| coupled/update | calcium/prior_sensitivity, record_cv/objective, voltage/passive_voltage | 6（awa_vca 内 3） | coupled_fig1d/judgment.py, coupled_fig1d/search.py, search_checks/coverage.py, search_checks/optimization_budget.py, search_checks/reference.py, search_checks/representative_rule_sensitivity.py | test_coupled_controls.py, test_coupled_readout_state.py, test_coupled_update.py |
| coupled/voltage_brake | calcium/prior_sensitivity, coupled/update, voltage/passive_voltage | 2（awa_vca 内 0） | coupled_fig1d/search.py, search_checks/reference.py | test_coupled_controls.py |
| figures/waveforms | base/timebase | 8（awa_vca 内 0） | coupled_fig1d/waveforms.py, coupled_fig5/judgment.py, coupled_fig5/waveforms.py, search_checks/coverage_waveforms.py, search_checks/residual_waveforms.py, thesis_figures/model_architecture_ml.py, thesis_figures/model_structure_en.py, v_metric/checks.py | — |
| output | — | 2（awa_vca 内 0） | v_metric/checks.py, v_metric/checks_fixed_n.py | test_output.py |
| record_cv/data | base/data, voltage/metrics | 6（awa_vca 内 3） | coupled_fig1d/judgment.py, coupled_fig1d/null_noise_comparison.py, coupled_fig1d/search.py, coupled_fig5/data.py, splits/fig1d.py, splits/fig5.py | record_cv_fixtures.py, test_ca_prior_sensitivity.py, test_fig5_coupled.py, test_record_cv_splits.py |
| record_cv/objective | base/ridge_readout, voltage/metrics, voltage/passive_voltage | 3（awa_vca 内 5） | coupled_fig1d/judgment.py, coupled_fig1d/search.py, coupled_fig5/data.py | test_voltage_models.py |
| record_cv/pc_readout | base/data, base/timebase, record_cv/objective, record_cv/scoring, reservoir/single_reservoir | 1（awa_vca 内 0） | coupled_fig1d/search.py | — |
| record_cv/scoring | record_cv/objective, voltage/metrics | 3（awa_vca 内 4） | coupled_fig1d/judgment.py, coupled_fig1d/null_comparison.py, coupled_fig1d/search.py | test_record_cv_scoring.py |
| record_cv/tasks | base/data, record_cv/objective, record_cv/scoring, record_cv/voltage_fit, reservoir/reservoir, reservoir/single_reservoir, voltage/amplification, voltage/delay_models, voltage/passive_voltage | 0（awa_vca 内 1） | — | test_ca_stage_a.py, test_record_cv_inner.py |
| record_cv/voltage_fit | record_cv/objective, voltage/amplification, voltage/stability | 0（awa_vca 内 1） | — | test_acceptance_rule.py, test_record_cv_inner.py, test_voltage_models.py |
| reservoir/reservoir | — | 0（awa_vca 内 3） | — | test_record_cv_splits.py |
| reservoir/single_reservoir | reservoir/reservoir | 1（awa_vca 内 3） | coupled_fig1d/search.py | test_coupled_controls.py, test_record_cv_splits.py |
| voltage/amplification | voltage/passive_voltage | 0（awa_vca 内 3） | — | test_voltage_models.py |
| voltage/delay_models | base/data | 0（awa_vca 内 1） | — | test_record_cv_splits.py |
| voltage/filter_readout | voltage/passive_voltage | 1（awa_vca 内 0） | coupled_fig1d/search.py | test_coupled_controls.py, test_coupled_leakage.py |
| voltage/metrics | — | 2（awa_vca 内 3） | v_metric/checks.py, v_metric/checks_fixed_n.py | test_v_metrics.py, test_voltage_models.py |
| voltage/passive_voltage | base/data | 0（awa_vca 内 8） | — | test_coupled_controls.py, test_coupled_update.py, test_voltage_models.py |
| voltage/stability | voltage/amplification, voltage/passive_voltage | 0（awa_vca 内 1） | — | test_voltage_models.py |
| voltage/tandem_readout | reservoir/reservoir, reservoir/single_reservoir | 1（awa_vca 内 0） | coupled_fig1d/search.py | test_coupled_controls.py |

## 3. configs が指す結果フォルダ

| config | 結果フォルダ |
|---|---|
| configs/ca_prior_sensitivity.json | 2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-28/ca_prior_sensitivity/035535 |
| configs/ca_prior_sensitivity_v4.json | 2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-28/ca_prior_sensitivity/035535<br>2026-11-29/ca_amplitude_precheck/201714<br>2026-11-29/ca_prior_sensitivity_v4/195705 |
| configs/ca_stage_a.json | 2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-29/ca_prior_sensitivity_v4/203639 |
| configs/convergence_diagnostic.json | 2026-11-22/formal_numeric_checks/173748<br>2026-11-22/record_cv_timing/191127 |
| configs/fig5_coupled_judgment.json | 2026-12-04/coupled_judgment/014927<br>2026-12-04/null_comparison/100038 |
| configs/record_cv_inner.json | 2026-11-22/formal_numeric_checks/200843 |
| configs/record_cv_outer.json | 2026-11-22/formal_numeric_checks/200843<br>2026-11-23/record_cv_inner/031609 |
| configs/v_metric_checks.json | results/2026-11-12/024650_outer_waveforms |

## 4. 実行フォルダの間の参照

実行フォルダの中のテキスト（REPORT・README・JSON・CSV）に書かれた、それより前の実行フォルダ。入力として読んだものと、本文で言及しただけのものを区別しない。コマンドの引数で渡して、どこにも書かなかった入力は出てこない。2026-11-17 までの移行前の形は対象外。

| 実行 | 参照する前の実行 |
|---|---|
| 2026-11-18/v_pool_peak_collect/051139 | 2026-11-18/v_pool_peak/033605 |
| 2026-11-19/v_beta_fine_grid/094324 | 2026-11-19/v_beta_tradeoff/051654 |
| 2026-11-19/v_gain_scaling/094724 | 2026-11-19/v_beta_fine_grid/094324<br>2026-11-19/v_beta_tradeoff/051654 |
| 2026-11-19/v_joint_leak_gain_collect/100559 | 2026-11-19/v_joint_leak_gain_trial/100100 |
| 2026-11-19/v_joint_leak_gain_collect/104105 | 2026-11-19/v_joint_leak_gain/100358 |
| 2026-11-20/v_joint_leak_gain_supplement/015218 | 2026-11-19/v_joint_leak_gain/100358<br>2026-11-19/v_joint_leak_gain_collect/104105 |
| 2026-11-22/jacobian_richardson_check/164112 | 2026-11-22/voltage_numeric_checks/162807 |
| 2026-11-22/convergence_diagnostic/192220 | 2026-11-22/record_cv_timing/191127 |
| 2026-11-23/record_cv_inner/031609 | 2026-11-22/formal_numeric_checks/200843 |
| 2026-11-23/record_cv_outer_refit/085605 | 2026-11-22/formal_numeric_checks/200843<br>2026-11-23/record_cv_inner/031609 |
| 2026-11-23/record_cv_outer_score/104237 | 2026-11-22/formal_numeric_checks/200843<br>2026-11-23/record_cv_inner/031609<br>2026-11-23/record_cv_outer_refit/085605 |
| 2026-11-24/record_cv_expansion/233355 | 2026-11-22/formal_numeric_checks/200843<br>2026-11-23/record_cv_inner/031609<br>2026-11-23/record_cv_outer_refit/085605<br>2026-11-23/record_cv_outer_score/104237 |
| 2026-11-24/record_cv_inner/233356 | 2026-11-22/formal_numeric_checks/200843<br>2026-11-24/record_cv_expansion/233355 |
| 2026-11-25/record_cv_outer_refit/001116 | 2026-11-22/formal_numeric_checks/200843<br>2026-11-24/record_cv_expansion/233355<br>2026-11-24/record_cv_inner/233356 |
| 2026-11-25/record_cv_inner/（18 実行 001649〜110908） | 2026-11-22/formal_numeric_checks/200843<br>2026-11-24/record_cv_expansion/233355 |
| 2026-11-25/record_cv_outer_refit/（18 実行 005248〜114358） | 2026-11-22/formal_numeric_checks/200843<br>2026-11-24/record_cv_expansion/233355<br>2026-11-25/record_cv_inner/（18 実行 001649〜110908） |
| 2026-11-25/record_cv_expansion_ledger_report/114716 | 2026-11-23/record_cv_inner/031609<br>2026-11-23/record_cv_outer_refit/085605<br>2026-11-24/record_cv_expansion/233355<br>2026-11-24/record_cv_inner/233356<br>2026-11-25/record_cv_inner/（18 実行 001649〜110908）<br>2026-11-25/record_cv_outer_refit/（19 実行 001116〜114358） |
| 2026-11-25/record_cv_expansion_score/115529 | 2026-11-24/record_cv_expansion/233355 |
| 2026-11-25/record_cv_outer_score/115530 | 2026-11-22/formal_numeric_checks/200843<br>2026-11-24/record_cv_expansion/233355<br>2026-11-24/record_cv_inner/233356<br>2026-11-25/record_cv_outer_refit/001116 |
| 2026-11-25/record_cv_outer_score/（18 実行 115531〜115548） | 2026-11-22/formal_numeric_checks/200843<br>2026-11-24/record_cv_expansion/233355<br>2026-11-25/record_cv_inner/（18 実行 001649〜110908）<br>2026-11-25/record_cv_outer_refit/（18 実行 005248〜114358） |
| 2026-11-25/record_cv_expansion_aggregate/115611 | 2026-11-23/record_cv_outer_score/104237<br>2026-11-24/record_cv_expansion/233355<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-25/record_cv_outer_score/（19 実行 115530〜115548） |
| 2026-11-25/record_cv_expansion_supplement/115746 | 2026-11-24/record_cv_expansion/233355<br>2026-11-25/record_cv_expansion_aggregate/115611 |
| 2026-11-25/record_cv_expansion_figures/140450 | 2026-11-24/record_cv_expansion/233355<br>2026-11-25/record_cv_expansion_aggregate/115611<br>2026-11-25/record_cv_expansion_supplement/115746 |
| 2026-11-25/v_conclusion_overview/164253 | 2026-11-25/record_cv_expansion_aggregate/115611<br>2026-11-25/record_cv_expansion_figures/140450<br>2026-11-25/record_cv_expansion_supplement/115746 |
| 2026-11-27/v_waveform_comparison/225718 | 2026-11-23/record_cv_outer_refit/085605<br>2026-11-23/record_cv_outer_score/104237<br>2026-11-24/record_cv_expansion/233355<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-25/record_cv_outer_refit/（19 実行 001116〜114358）<br>2026-11-25/record_cv_outer_score/（19 実行 115530〜115548） |
| 2026-11-28/v_waveform_figures_en/012037 | 2026-11-27/v_waveform_comparison/225718 |
| 2026-11-28/ca_prior_sensitivity/035535 | 2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529 |
| 2026-11-28/ca_prior_sensitivity/042247 | 2026-11-23/record_cv_outer_refit/085605<br>2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-25/record_cv_outer_refit/（19 実行 001116〜114358）<br>2026-11-28/ca_prior_sensitivity/035535 |
| 2026-11-28/ca_stage05_decision/054534 | 2026-11-28/ca_prior_sensitivity/042247 |
| 2026-11-28/ca_recovery_noise_floor/124517 | 2026-11-28/ca_prior_sensitivity/042247 |
| 2026-11-29/v_conclusion_csv_check/193920 | 2026-11-25/record_cv_expansion_aggregate/115611<br>2026-11-25/record_cv_expansion_figures/140450<br>2026-11-25/record_cv_expansion_supplement/115746<br>2026-11-25/v_conclusion_overview/164253 |
| 2026-11-29/ca_prior_sensitivity_v4/195705 | 2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-28/ca_prior_sensitivity/035535 |
| 2026-11-29/ca_prior_sensitivity_v4/202759 | 2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-28/ca_prior_sensitivity/035535<br>2026-11-29/ca_amplitude_precheck/201714<br>2026-11-29/ca_prior_sensitivity_v4/195705 |
| 2026-11-29/ca_prior_sensitivity_v4/203639 | 2026-11-23/record_cv_outer_refit/085605<br>2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-25/record_cv_outer_refit/（19 実行 001116〜114358）<br>2026-11-28/ca_prior_sensitivity/035535<br>2026-11-29/ca_amplitude_precheck/201714<br>2026-11-29/ca_prior_sensitivity_v4/195705 |
| 2026-11-30/ca_v4_power_checks/011340 | 2026-11-29/ca_prior_sensitivity_v4/203639 |
| 2026-11-30/ca_stage_a/045928 | 2026-11-23/record_cv_outer_refit/085605<br>2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-25/record_cv_outer_refit/（19 実行 001116〜114358）<br>2026-11-29/ca_prior_sensitivity_v4/203639 |
| 2026-11-30/ca_stage_a_freeze_check/053038 | 2026-11-30/ca_stage_a/045928 |
| 2026-11-30/ca_stage_a/180613 | 2026-11-23/record_cv_outer_score/104237<br>2026-11-25/record_cv_expansion_score/115529<br>2026-11-29/ca_prior_sensitivity_v4/203639<br>2026-11-30/ca_stage_a/045928 |
| 2026-11-30/ca_stage_a_waveforms/183357 | 2026-11-30/ca_stage_a/045928・180613 |
| 2026-11-30/ca_stage_a_fold_summary/193125 | 2026-11-30/ca_stage_a/045928・180613 |
| 2026-11-30/ca_stage_a_report_materials/212230 | 2026-11-23/record_cv_outer_refit/085605<br>2026-11-25/record_cv_outer_refit/（19 実行 001116〜114358） |
| 2026-12-01/ca_stage_a_waveforms_grid/（4 実行 055509〜062044） | 2026-11-30/ca_stage_a/045928 |
| 2026-12-01/coupled_quick_check/081854 | 2026-11-23/record_cv_outer_refit/085605<br>2026-11-25/record_cv_outer_refit/001116・005248・012637<br>2026-11-30/ca_stage_a/045928・180613 |
| 2026-12-01/v_ca_record_covariation/102619 | 2026-12-01/v_ca_record_covariation/100745 |
| 2026-12-02/pc_readout_reconstruction/054427 | 2026-12-01/reservoir_effective_dim/151347 |
| 2026-12-03/coupled_evaluation/231132 | 2026-12-03/coupled_search/121543 |
| 2026-12-04/coupled_judgment/014927 | 2026-12-03/coupled_evaluation/231132 |
| 2026-12-04/null_comparison/100038 | 2026-12-03/coupled_evaluation/231132 |
| 2026-12-04/coupled_waveforms/101657 | 2026-12-03/coupled_evaluation/231132 |
| 2026-12-04/v_drive_decomposition/141129 | 2026-12-03/coupled_evaluation/231132 |
| 2026-12-04/fig5_coupled_evaluation/152645 | 2026-12-03/coupled_search/121543 |
| 2026-12-04/fig5_coupled_evaluation/153303 | 2026-12-04/fig5_coupled_search/141606 |
| 2026-12-04/fig5_coupled_judgment/154015 | 2026-12-04/coupled_judgment/014927<br>2026-12-04/fig5_coupled_evaluation/152645・153303<br>2026-12-04/null_comparison/100038 |
| 2026-12-04/null_noise_comparison/195204 | 2026-12-03/coupled_evaluation/231132<br>2026-12-04/fig5_coupled_evaluation/152645・153303 |
| 2026-12-04/bound_summary/195753 | 2026-12-03/coupled_evaluation/231132<br>2026-12-04/fig5_coupled_evaluation/152645・153303 |
| 2026-12-04/chi_zm_sensitivity/200755 | 2026-12-03/coupled_evaluation/231132<br>2026-12-03/coupled_search/121543<br>2026-12-04/fig5_coupled_evaluation/153303<br>2026-12-04/fig5_coupled_search/141606 |
| 2026-12-05/coupled_waveforms/045609 | 2026-12-04/coupled_waveforms/101657<br>2026-12-04/fig5_coupled_evaluation/152645・153303 |
| 2026-12-07/prediction_timing/094628 | 2026-12-03/coupled_evaluation/231132<br>2026-12-04/fig5_coupled_evaluation/152645・153303 |
| 2026-12-07/h2_peak_checks/103130 | 2026-12-03/coupled_evaluation/231132<br>2026-12-04/coupled_judgment/014927<br>2026-12-04/fig5_coupled_evaluation/152645・153303<br>2026-12-04/fig5_coupled_judgment/154015 |
| 2026-12-07/ca_readout_state/110825・111549 | 2026-12-03/coupled_evaluation/231132 |
| 2026-12-07/ca_readout_state/110910・111833 | 2026-12-04/fig5_coupled_evaluation/153303 |
| 2026-12-07/ca_readout_judgment/112107 | 2026-12-03/coupled_evaluation/231132<br>2026-12-07/ca_readout_state/111549 |
| 2026-12-07/ca_readout_judgment/112110 | 2026-12-04/coupled_judgment/014927<br>2026-12-04/fig5_coupled_evaluation/153303<br>2026-12-04/null_comparison/100038<br>2026-12-07/ca_readout_state/111833 |
| 2026-12-08/ca_filter_removed/092600 | 2026-12-08/ca_filter_removed/082717 |
| 2026-12-08/optimization_budget_check/134723 | 2026-12-03/coupled_evaluation/231132<br>2026-12-04/fig5_coupled_evaluation/153303 |
| 2026-12-08/optimization_budget_followup/140947 | 2026-12-08/optimization_budget_check/134723 |
| 2026-12-09/representative_rule_sensitivity/093744・104235 | 2026-12-03/coupled_search/121543 |
| 2026-12-09/representative_rule_sensitivity/104858 | 2026-12-04/fig5_coupled_search/141606 |
| 2026-12-09/coupling_scale_check/115149 | 2026-12-03/coupled_evaluation/231132<br>2026-12-04/fig5_coupled_evaluation/152645・153303 |
| 2026-12-09/representative_rule_comparison/115229 | 2026-12-09/representative_rule_sensitivity/093744 |
| 2026-12-09/representative_rule_comparison/115346 | 2026-12-03/coupled_evaluation/231132<br>2026-12-04/coupled_judgment/014927<br>2026-12-04/fig5_coupled_evaluation/152645・153303<br>2026-12-04/fig5_coupled_judgment/154015<br>2026-12-04/null_comparison/100038<br>2026-12-04/null_noise_comparison/195204<br>2026-12-09/representative_rule_sensitivity/093744・104235・104858 |
| 2026-12-09/representative_rule_followup/121650 | 2026-12-03/coupled_evaluation/231132<br>2026-12-03/coupled_search/121543<br>2026-12-04/fig5_coupled_evaluation/152645・153303<br>2026-12-04/fig5_coupled_search/141606<br>2026-12-09/representative_rule_comparison/115346<br>2026-12-09/representative_rule_sensitivity/093744・104235・104858 |
| 2026-12-09/search_coverage_check/214527・225619 | 2026-12-03/coupled_search/121543<br>2026-12-09/representative_rule_sensitivity/093744・104235 |
| 2026-12-10/search_coverage_check/001203 | 2026-12-04/fig5_coupled_search/141606<br>2026-12-09/representative_rule_sensitivity/104858 |
| 2026-12-10/search_sufficiency_summary/120221・135212 | 2026-12-04/coupled_judgment/014927<br>2026-12-04/null_comparison/100038<br>2026-12-09/search_coverage_check/214527・225619<br>2026-12-10/search_coverage_check/001203<br>2026-12-10/search_reference_check/013511 |
| 2026-12-10/coupled_waveforms/144400 | 2026-12-04/coupled_waveforms/101657<br>2026-12-05/coupled_waveforms/045609<br>2026-12-09/search_coverage_check/214527・225619<br>2026-12-10/search_coverage_check/001203 |
| 2026-12-10/search_reference_fold_comparison/225515 | 2026-12-10/search_coverage_check/001203<br>2026-12-10/search_reference_check/013511・224841 |
| 2026-12-11/coupled_residuals/124123・131609 | 2026-12-09/search_coverage_check/214527・225619<br>2026-12-10/coupled_waveforms/144400<br>2026-12-10/search_coverage_check/001203 |
