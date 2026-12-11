# docs の索引（2026-12-10 作成、2026-12-11 にフォルダへ分けた）

文書は区分ごとのフォルダ（current・coupled・calcium・voltage・b1・pages）に置く（2026-12-11、利用者の判断）。
例外：凍結の manifest に sha256 とパスが記録された 15 本は、照合を壊さないため docs/ の直下に残し、本来の区分の表に「凍結のため直下」と付けて並べる。
過去の結果フォルダ（REPORT・config）や configs/ は移動前のパス（docs/<名前>）を書いている。今のパスは [moved_docs.md](moved_docs.md) の対応表で引く。
種類：計画（実行前に合意したもの）、仕様、まとめ・結果・解釈、critic の材料（critic に渡した 1 ページの材料。主の解釈を含まない）。
新しい文書を足したら、この索引に 1 行足す。古い版・下書きは docs/history/ にある。

## 1. 今使う文書（入口）

今の方針・進捗・計画・コードの地図。新しく読む人はここから。

| 文書 | 種類 | 題 |
|---|---|---|
| [research.md](current/research.md) | まとめ・結果・解釈 | 研究方針（短縮版） |
| [handoff.md](current/handoff.md) | まとめ・結果・解釈 | 引き継ぎ（2026-11-09 時点） |
| [thesis_storyline.md](current/thesis_storyline.md) | まとめ・結果・解釈 | 修論の筋書き（2026-12-07、第 3 版。関門 1 で確定した方針。エージェントに渡す用） |
| [thesis_direction_plan.md](current/thesis_direction_plan.md) | 計画 | 修論の方針の切り替えの進め方（2026-12-07、第 3 版。関門 1 を確定） |
| [existing_evaluation_synthesis.md](current/existing_evaluation_synthesis.md) | まとめ・結果・解釈 | 既存の評価の統合（第 2 段の作業 A。2026-12-07、第 4 版） |
| [verification_roadmap.md](current/verification_roadmap.md) | まとめ・結果・解釈 | 検証のロードマップ：仮説・手筈・実装・結果の対応（2026-12-07 時点） |
| [argument_history.md](current/argument_history.md) | まとめ・結果・解釈 | 議論の流れ：SMO-ESN から段階 3 まで（2026-12-08 時点） |
| [compared_models.md](current/compared_models.md) | まとめ・結果・解釈 | 比較に用いているモデルのまとめ（2026-12-09） |
| [explanatory_models_plan.md](current/explanatory_models_plan.md) | 計画 | 第 2 段（説明モデルの比較）の計画（2026-12-07、第 3 版。利用者が承認） |
| [search_coverage_check_plan.md](current/search_coverage_check_plan.md) | 計画 | 探し方の確認：判定の fold と全モデルで、開始点を 64 にする（計画 第 3 版、2026-12-09） |
| [egl19_perturbation_plan.md](current/egl19_perturbation_plan.md) | 計画 | EGL-19 の変異を、結合モデルの流入の項の摂動として扱う（計画 第 2 版、2026-12-10） |
| [code_map.md](current/code_map.md) | まとめ・結果・解釈 | コードと結果の地図（2026-12-09 作り直し、2026-12-10 に共通の土台を整理） |
| [code_dependencies.md](current/code_dependencies.md) | まとめ・結果・解釈 | コードの依存と、実行フォルダの参照（生成物） |
| [removed_code.md](current/removed_code.md) | まとめ・結果・解釈 | main から消したコード（2026-12-10） |
| [common_base_plan.md](current/common_base_plan.md) | 計画 | 共通の土台の整理と、結合モデルの 2 つの区切りのブランチ（計画 第 1 版、2026-12-10） |
| [code_retention_plan.md](current/code_retention_plan.md) | 計画 | どのコードを main に残すか（議論用の案 第 1 版、2026-12-10） |

## 2. 結合モデル（2026-12-01〜）

結合モデルの構想・実装・本評価・帰無との比較・Fig5AB・段階 3・探し方の確認。修論の第 2 段の主な材料。

| 文書 | 種類 | 題 |
|---|---|---|
| [ca_readout_state_plan.md](coupled/ca_readout_state_plan.md) | 計画 | 段階 3 の計画：Ca の読み出し元の状態を、ブレーキ・不活性化の状態から分ける（2026-12-07、第 4 版。時間の条件は案 1（利用者の判断）。段 3 は、この版・段 2 の集計・判定スクリプトを利用者が確認してから承認する） |
| [chi_zm_sensitivity_plan.md](coupled/chi_zm_sensitivity_plan.md) | 計画 | χ_zm の上限を 1000 に広げた感度確認の計画（2026-12-04、利用者が承認） |
| [comparison_criteria_plan.md](coupled/comparison_criteria_plan.md) | 計画 | モデルの比較の判定の基準：計画（下書き、2026-12-02） |
| [coupled_evaluation_plan.md](coupled/coupled_evaluation_plan.md) | 計画 | 結合モデルの評価の計画（全文の下書き、2026-12-02） |
| [coupled_quick_check_plan.md](coupled/coupled_quick_check_plan.md) | 計画 | 構想（結合モデル）の簡略な確認：計画（確定版、2026-12-01） |
| [data_properties_plan.md](coupled/data_properties_plan.md) | 計画 | 第 1 段：データに現れる性質の確認の計画（2026-12-07、第 4 版。関門 2 の実行を承認済み） |
| [fig5_coupled_plan.md](coupled/fig5_coupled_plan.md) | 計画 | Fig5AB の N2 の中で当てはめ直す検証の計画（2026-12-04、利用者が承認） |
| [null_comparison_plan.md](coupled/null_comparison_plan.md) | 計画 | 学習平均との組比較と、収束の有無による再集計の計画（2026-12-04、案） |
| [null_noise_plan.md](coupled/null_noise_plan.md) | 計画 | 雑音を除いた帰無で比べ直す計画（2026-12-04、利用者が承認） |
| [optimization_budget_check_plan.md](coupled/optimization_budget_check_plan.md) | 計画 | 最適化の量の確認：計画（第 2 版、2026-12-08、critic 後・未実行） |
| [representative_rule_sensitivity_plan.md](coupled/representative_rule_sensitivity_plan.md) | 計画 | 計画：代表解の規則を変えたときの本評価の判定の感度（第 4 版、利用者の承認・smoke 済み、本番未実行、2026-12-09） |
| [reservoir_reduction_plan.md](coupled/reservoir_reduction_plan.md) | 計画 | リザバーのノード数を減らし、主成分だけを使う：計画（案、2026-12-01） |
| [v_ca_record_covariation_plan.md](coupled/v_ca_record_covariation_plan.md) | 計画 | V と Ca の記録ごとの対応の確認：計画（2026-12-01、利用者と合意） |
| [coupled_implementation_spec.md](coupled/coupled_implementation_spec.md) | 仕様 | 結合モデルと比較モデルの実装：詳細設計（2026-12-03 時点） |
| [coupled_update_spec.md](coupled/coupled_update_spec.md) | 仕様 | 結合モデルの 1 フレームの更新：仕様書（2026-12-01、確定案を 2026-12-02 に追加） |
| [coupled_implementation_report.md](coupled/coupled_implementation_report.md) | まとめ・結果・解釈 | 結合モデルの検証の実装の報告（2026-12-05 時点） |
| [coupled_progress_report.md](coupled/coupled_progress_report.md) | まとめ・結果・解釈 | 結合モデルの検証の中間報告（2026-12-04 時点、Fig5AB の結果を追記） |
| [ca_readout_state_critic_brief.md](coupled/ca_readout_state_critic_brief.md) | critic の材料 | critic 用の材料：段階 3 の計画（2026-12-07） |
| [coupled_concept_critic_brief.md](coupled/coupled_concept_critic_brief.md) | critic の材料 | 結合モデルの構想案：批判のための材料（2026-12-01、第 3 版：4 節に M4 の版を追加。critic は第 2 版で 1 回通した） |
| [coupled_judgment_critic_material.md](coupled/coupled_judgment_critic_material.md) | critic の材料 | critic 用の材料：結合モデルの本評価の判定（2026-12-04） |
| [critic_brief_evaluation_plan.md](coupled/critic_brief_evaluation_plan.md) | critic の材料 | critic 用の材料：結合モデルの評価の計画（2026-12-02） |
| [data_properties_critic_brief.md](coupled/data_properties_critic_brief.md) | critic の材料 | critic 用の材料：第 1 段（データに現れる性質の確認）の計画（2026-12-07） |
| [data_properties_result_critic_brief.md](coupled/data_properties_result_critic_brief.md) | critic の材料 | critic 用の材料：第 1 段の結果（2026-12-07、results/2026-12-07/data_properties/080701） |
| [null_noise_fig5_critic_material.md](coupled/null_noise_fig5_critic_material.md) | critic の材料 | critic 用の材料：帰無の雑音を除いた比べ直しと、Fig5AB での当てはめ直し（2026-12-04） |
| [optimization_budget_check_critic_brief.md](coupled/optimization_budget_check_critic_brief.md) | critic の材料 | critic 用の材料：最適化の量の確認の計画（2026-12-08） |
| [optimization_budget_check_result_critic_brief.md](coupled/optimization_budget_check_result_critic_brief.md) | critic の材料 | critic 用の材料：最適化の量の確認の結果（2026-12-08） |
| [representative_rule_sensitivity_critic_brief.md](coupled/representative_rule_sensitivity_critic_brief.md) | critic の材料 | critic 用の材料：代表解の規則の感度分析の計画（2026-12-09） |
| [representative_rule_sensitivity_result_critic_brief.md](coupled/representative_rule_sensitivity_result_critic_brief.md) | critic の材料 | critic への材料：代表解の規則の感度の結果（2026-12-09） |
| [representative_rule_writing_critic_brief.md](coupled/representative_rule_writing_critic_brief.md) | critic の材料 | critic（2 体目）への材料：代表解の規則の感度を、修論でどう書くかの案（2026-12-09） |
| [search_coverage_check_critic_brief.md](coupled/search_coverage_check_critic_brief.md) | critic の材料 | critic への材料：探し方の確認の計画（2026-12-09） |
| [search_sufficiency_critic_brief.md](coupled/search_sufficiency_critic_brief.md) | critic の材料 | critic への材料：探索の絶対的な十分性の確認（2026-12-09） |
| [search_sufficiency_result_critic_brief.md](coupled/search_sufficiency_result_critic_brief.md) | critic の材料 | critic への材料：探し方の確認の結果（2026-12-10） |
| [stage2_claims_critic_brief.md](coupled/stage2_claims_critic_brief.md) | critic の材料 | critic 用の材料：第 2 段の主張の案（2026-12-07） |
| [v_ca_record_covariation_critic_brief.md](coupled/v_ca_record_covariation_critic_brief.md) | critic の材料 | V と Ca の記録ごとの対応：批判のための材料（2026-12-01） |
| [search_sufficiency_critic_material.md](coupled/search_sufficiency_critic_material.md) | critic の材料 | 探し方の十分性と判定の依存（2026-12-10。末尾に critic の指摘とデータでの確認） |
| [residual_waveforms_plan.md](coupled/residual_waveforms_plan.md) | 計画 | fold ごとの残差の図（計画 第 1 版、2026-12-11、利用者が承認） |

## 3. Ca の検証（2026-11-28〜12-01）

記録単位 CV での V → Ca の段階 0.5・段階 A。実行スクリプトは main から消した（coupled-64start にある）。

| 文書 | 種類 | 題 |
|---|---|---|
| [ca_record_cv_plan.md](ca_record_cv_plan.md) | 計画 | Ca を含む検証の計画：記録単位 CV での V → Ca の段階（凍結のため直下） |
| [ca_record_cv_plan_v4.md](ca_record_cv_plan_v4.md) | 計画 | Ca 計画 第 4.0 版：段階 0.5 の最適化の診断・識別・検出力の作り直し（凍結のため直下） |
| [ca_record_cv_plan_v4_appendix.md](ca_record_cv_plan_v4_appendix.md) | 計画 | Ca 計画 第 4.0 版の付録 A（2026-11-29）（凍結のため直下） |
| [ca_record_cv_plan_v4_appendix_b.md](ca_record_cv_plan_v4_appendix_b.md) | 計画 | Ca 計画 第 4.0 版の付録 B（2026-11-29）（凍結のため直下） |
| [ca_record_cv_plan_v4_appendix_c.md](ca_record_cv_plan_v4_appendix_c.md) | 計画 | Ca 計画 第 4.0 版の付録 C（2026-11-29）（凍結のため直下） |
| [ca_record_cv_plan_v4_appendix_d.md](ca_record_cv_plan_v4_appendix_d.md) | 計画 | Ca 計画 第 4.0 版の付録 D（2026-11-30）：第 2 回の承認と、段階 A の読み方の事前固定（凍結のため直下） |
| [ca_record_cv_plan_v4_appendix_e.md](ca_record_cv_plan_v4_appendix_e.md) | 計画 | Ca 計画 第 4.0 版の付録 E（2026-11-30）：腕 C の追加と、広げた境界 × exp の取りやめ（凍結のため直下） |
| [ca_record_cv_plan_v4_draft.md](calcium/ca_record_cv_plan_v4_draft.md) | 計画 | Ca 計画 第 4 版の草案：段階 0.5 の最適化の診断・識別・検出力の作り直し |
| [ca_waveform_eval_plan.md](calcium/ca_waveform_eval_plan.md) | 計画 | Ca 段階 A の再現波形の評価：計画（案、2026-12-01） |
| [ca_stage05_spec.md](calcium/ca_stage05_spec.md) | 仕様 | Ca 検証 段階 0.5（第 4.0 版）の仕様：full 203639 の実行時点 |
| [ca_stage_a_scope.md](ca_stage_a_scope.md) | 仕様 | 段階 A の実装の範囲（定義、2026-11-30 合意）（凍結のため直下） |
| [ca_validation_spec.md](calcium/ca_validation_spec.md) | 仕様 | V → Ca の検証の仕様（現状のまとめ） |
| [ca_stage05_history.md](calcium/ca_stage05_history.md) | まとめ・結果・解釈 | Ca 検証の経緯：V からの接続から、段階 0.5（第 4.0 版）の full の実行まで |
| [ca_stage_a_interpretation.md](calcium/ca_stage_a_interpretation.md) | まとめ・結果・解釈 | Ca 段階 A：解釈の文章（critic を 1 回通し、利用者の確認で確定、2026-11-30） |
| [ca_stage_a_interpretation_draft.md](calcium/ca_stage_a_interpretation_draft.md) | まとめ・結果・解釈 | Ca 段階 A：解釈の文章（案。critic を 1 回通す前） |
| [ca_stage_a_reading_notes.md](calcium/ca_stage_a_reading_notes.md) | まとめ・結果・解釈 | Ca 段階 A：採点の結果の読み方の注意（採点の前に固定、2026-11-30） |
| [ca_stage_a_report.md](calcium/ca_stage_a_report.md) | まとめ・結果・解釈 | Ca 段階 A の報告：V → Ca の変換の比較（2026-11-30） |
| [ca_stage_a_summary.md](calcium/ca_stage_a_summary.md) | まとめ・結果・解釈 | Ca の検証（段階 0.5・段階 A）のまとめ（2026-11-30） |
| [ca_v4_critic_brief.md](calcium/ca_v4_critic_brief.md) | critic の材料 | critic に渡す材料：Ca 計画 第 4 版（段階 0.5 の作り直し） |
| [ca_v4_result_critic_brief.md](calcium/ca_v4_result_critic_brief.md) | critic の材料 | critic への材料：Ca 段階 0.5（第 4.0 版）の結果（2026-11-30） |

## 4. V の検証（2026-11-12〜11-29）

V の指標、構造探索（128 ノード）、段階 A の探索、10⁻⁶ の山の診断、記録単位 CV。実行スクリプトの多くは main から消した。

| 文書 | 種類 | 題 |
|---|---|---|
| [peak_1e6_plan.md](voltage/peak_1e6_plan.md) | 計画 | 計画：10⁻⁶ の鋭い山が再現されない理由の切り分け（記述・診断） |
| [peak_representation_plan.md](voltage/peak_representation_plan.md) | 計画 | 計画：10⁻⁶ の鋭い V の山についての、固定状態での表現能力の診断（A〜C） |
| [search_comparison_plan.md](voltage/search_comparison_plan.md) | 計画 | 計画：リザバー 4 変数の探索方法の比較（Sobol 継続 対 ベイズ最適化） |
| [structure_search_128_plan.md](voltage/structure_search_128_plan.md) | 計画 | 計画：128 ノード基準での構造・探索範囲・最適化方法の再検証（確定版、2026-11-11） |
| [structure_search_128_revision_plan.md](structure_search_128_revision_plan.md) | 計画 | 改訂計画：128 ノードの構造比較を、範囲・相互作用・予算まで含めて検証する（第 2 版、2026-11-11）（凍結のため直下） |
| [v_aligned_target_plan.md](voltage/v_aligned_target_plan.md) | 計画 | 山の時刻をそろえた目標での、段階 A の代表候補の読み出しの解き直し（計画） |
| [v_beta_fine_grid_plan.md](voltage/v_beta_fine_grid_plan.md) | 計画 | β 格子の局所的な細分化による、両立領域の取りこぼしの点検（計画） |
| [v_beta_tradeoff_plan.md](voltage/v_beta_tradeoff_plan.md) | 計画 | 同じ目標・同じ条件での、β による in-sample と LOCO の山の対応（計画） |
| [v_final_eval_plan.md](v_final_eval_plan.md) | 計画 | 計画：V の探索の代表候補の 10⁻⁷ での追加評価（固定仕様の案）（凍結のため直下） |
| [v_gain_scaling_plan.md](voltage/v_gain_scaling_plan.md) | 計画 | 倍率だけを変えたときの、ピーク適合と保持予測の対応（計画） |
| [v_joint_leak_gain_plan.md](voltage/v_joint_leak_gain_plan.md) | 計画 | 既存の同時探索の点への、in-sample と seed ごとのピーク診断の追加（計画） |
| [v_metric_plan.md](v_metric_plan.md) | 計画 | 計画：V の評価対象と評価指標の設計・確認・凍結（凍結のため直下） |
| [v_peak_stability_plan.md](voltage/v_peak_stability_plan.md) | 計画 | 計画：10⁻⁶ の初期の山の安定性と、固定予測の誤差の記述（学習なし） |
| [v_pool_peak_plan.md](voltage/v_pool_peak_plan.md) | 計画 | 段階 A の Sobol の点の集合で、10⁻⁶ の山の到達範囲と、J_N による選択の位置を見る（計画） |
| [v_record_cv_acceptance_plan.md](voltage/v_record_cv_acceptance_plan.md) | 計画 | 非線形の当てはめの採用判定と継続の規則：改訂の計画（案） |
| [v_record_cv_expansion_plan.md](voltage/v_record_cv_expansion_plan.md) | 計画 | 記録単位 CV の手順を、残りの外側 fold・分割セットへ広げる計画（案） |
| [v_record_cv_inner_plan.md](voltage/v_record_cv_inner_plan.md) | 計画 | 記録単位 CV の限定実験（分割セット 1・外側 fold 1 の内側 3 fold）：実装と実行の計画（案） |
| [v_record_cv_outer_plan.md](voltage/v_record_cv_outer_plan.md) | 計画 | 記録単位 CV の限定実験（分割セット 1・外側 fold 1）：外側の再学習と採点の実装計画 |
| [v_search_plan.md](v_search_plan.md) | 計画 | 計画：4 濃度 LOCO での V の探索（主指標 N0）（凍結のため直下） |
| [v_structure_completion_plan.md](voltage/v_structure_completion_plan.md) | 計画 | 計画：P128・DL・NL を段階 A にも加え、8 モデルで構造を比べる（案） |
| [v_structure_extension_plan.md](v_structure_extension_plan.md) | 計画 | 並列構造とリザバーを使わない時系列モデルを加えた V の比較（計画）（凍結のため直下） |
| [outer_evaluation_128_spec.md](outer_evaluation_128_spec.md) | 仕様 | 外側の評価の固定仕様（128 ノードの本探索、2026-11-12 確定）（凍結のため直下） |
| [structure_comparison_design.md](voltage/structure_comparison_design.md) | 仕様 | 設計書：基本構造（二段リザバー）の妥当性を検証する比較対象 |
| [structure_search_128_spec.md](structure_search_128_spec.md) | 仕様 | 本探索の仕様と根拠（128 ノード構造比較、current・wide）（凍結のため直下） |
| [v_record_cv_design.md](voltage/v_record_cv_design.md) | 仕様 | V 生成モデル 第 1 段階：記録単位 CV での構造比較の設計（レビュー用草案） |
| [v_search_spec.md](voltage/v_search_spec.md) | 仕様 | 仕様書：4 濃度 LOCO での V の探索（実行中の本探索） |
| [explored_parameters.md](voltage/explored_parameters.md) | まとめ・結果・解釈 | これまでに探索したパラメータと、固定したままのパラメータ（V の読み出し） |
| [structure_search_128_conclusion.md](voltage/structure_search_128_conclusion.md) | まとめ・結果・解釈 | 128 ノードの構造探索：外側の評価の考察・結論 |
| [v_nested_conclusion.md](voltage/v_nested_conclusion.md) | まとめ・結果・解釈 | 入れ子の比較（P128・DL・NL を追加）：外側の評価の解釈（案） |
| [v_results_nrmse_parameters.md](voltage/v_results_nrmse_parameters.md) | まとめ・結果・解釈 | V の結果のまとめ：NRMSE とパラメータ |
| [v_search_parameters.md](voltage/v_search_parameters.md) | まとめ・結果・解釈 | 段階 A の探索で選ばれたパラメータのまとめ |
| [v_stage_a_computation.md](voltage/v_stage_a_computation.md) | まとめ・結果・解釈 | 段階 A：1 つの候補を採点するまでの計算（ループと最小の処理） |
| [v_stage_a_detail.md](voltage/v_stage_a_detail.md) | まとめ・結果・解釈 | 段階 A（4 濃度 LOCO での V の探索）の詳細なまとめ |
| [v_validation_conclusion.md](voltage/v_validation_conclusion.md) | まとめ・結果・解釈 | V の検証の解釈と結論（案） |
| [v_validation_overview.md](voltage/v_validation_overview.md) | まとめ・結果・解釈 | V 検証の総括：何を、なぜ検証し、どこまで分かり、何が未解決か |
| [validation_synthesis.md](voltage/validation_synthesis.md) | まとめ・結果・解釈 | 既存の検証から言えることと、今後の検証への含意（整理） |
| [v_beta_tradeoff_critic_material.md](voltage/v_beta_tradeoff_critic_material.md) | critic の材料 | critic 用資料：β による in-sample と LOCO の山の対応（2026-11-19） |
| [v_fine_grid_gain_critic_material.md](voltage/v_fine_grid_gain_critic_material.md) | critic の材料 | critic 用資料：2 つの診断計画（2026-11-19） |
| [v_joint_leak_gain_critic_material.md](voltage/v_joint_leak_gain_critic_material.md) | critic の材料 | critic への材料：既存の同時探索点への 10⁻⁶ のピーク診断（2026-11-20） |
| [v_peak_deficit_critic_material.md](voltage/v_peak_deficit_critic_material.md) | critic の材料 | critic への材料：V の 10⁻⁶ の山の不足の解釈（2026-11-19） |
| [v_peak_diagnostics_conclusion_critic.md](voltage/v_peak_diagnostics_conclusion_critic.md) | critic の材料 | critic 用資料：10⁻⁶ の山の不足の診断について、修論用の短い結論の案（2026-11-19） |
| [v_record_cv_critic_brief.md](voltage/v_record_cv_critic_brief.md) | critic の材料 | critic への依頼：V 生成モデルの記録 CV での構造比較の設計（2026-11-22） |
| [v_validation_overview_critic_brief.md](voltage/v_validation_overview_critic_brief.md) | critic の材料 | critic への依頼：V 検証の総括（初稿）の点検（2026-11-20） |

## 5. B1 と初期の比較（2026-11-09〜11-11）

前の枠組み（B1）と、移行直後の Ca 経路・重み・Fig5 への転移の計画。

| 文書 | 種類 | 題 |
|---|---|---|
| [ca_pathway_plan.md](b1/ca_pathway_plan.md) | 計画 | 固定状態での Ca 経路の比較：計画（第 2 版、2026-11-10、骨格は条件付きで承認・本実行は未承認） |
| [ca_structure_plan.md](b1/ca_structure_plan.md) | 計画 | 計画：共通の現行 Ca 変換を付けた構造比較（Ca を外した濃度で評価する） |
| [ca_weight_plan.md](b1/ca_weight_plan.md) | 計画 | Ca の学習での濃度の重み（個体等重みと濃度等重み）の比較：計画（第 1 版、未承認・未実行） |
| [fig5_gain_plan.md](b1/fig5_gain_plan.md) | 計画 | Fig5 へのパネル共通の観測ゲインの較正の計画（2026-11-11、骨格は条件付きで承認） |
| [fig5_transfer_plan.md](b1/fig5_transfer_plan.md) | 計画 | Fig5AB の N2 への補助転移の計画（2026-11-10、承認済み） |
| [optimization_spec_audit.md](b1/optimization_spec_audit.md) | 仕様 | 現行 B1 の最適化手順の仕様監査 |
| [b1_parameters_weights.md](b1/b1_parameters_weights.md) | まとめ・結果・解釈 | B1（gated_ca_v1）の係数と、計算での重みづけ |

## 6. HTML（ページの下書き）

どこからも参照されていない。中身はページの下書きで、今の作業では使わない。

- [ca_stage_a_page_template.html](pages/ca_stage_a_page_template.html)
- [comparison_models_detail_page.html](pages/comparison_models_detail_page.html)
- [comparison_models_page.html](pages/comparison_models_page.html)
- [coupled_arrow_intent_page.html](pages/coupled_arrow_intent_page.html)
- [coupled_status_page.html](pages/coupled_status_page.html)
- [coupled_transition_page.html](pages/coupled_transition_page.html)
- [vca_concept_page.html](pages/vca_concept_page.html)
