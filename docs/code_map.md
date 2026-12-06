# コードの地図（2026-11-11 作成）

ルートにあるスクリプトを、**検証の近さ**で分けた地図である。
- 予定の場所（`scripts/` 以下の階層）は、利用者と相談中の案で、まだ移していない。
- 今のパスで動く。過去の REPORT に書いたコマンドも、今のパスのままである。
- 移すときは、この表に新旧の対応を残す。

## 1. 階層の案（検証の近さ）

```
scripts/
├── model/                          モデルの形成
│   ├── baseline/                   B1 全体（V と Ca）の学習・評価と、その検算
│   ├── voltage/                    V の側（リザバー → V）
│   │   ├── peak/                   10⁻⁶ の山の記述と表現
│   │   ├── structure/              構造の比較（100 ノード）
│   │   ├── search/                 探索方法の比較（100 ノード）
│   │   └── structure128/           128 ノードでの構造・範囲・探索の再検証
│   │       ├── search/             本探索
│   │       ├── numerics/           状態診断と、β・解き方の確認
│   │       ├── diagnostics/        第 3 層（探索後の集計と断面）
│   │       └── outer/              外側の評価（未承認）
│   └── calcium/                    V → Ca の側
│       ├── fit_checks/             Ca の係数の数値検算
│       ├── structure/              共通の Ca 変換を付けた構造比較
│       ├── pathway/                Ca の経路の比較
│       └── weight/                 Ca の学習の重み
└── transfer/                       外部のデータ（Fig5）での確認
```

今の場所のまま変えないもの：
- `awa_vca/`（モデルの部品）、`tests/`、`data/`（対応表と、その作成スクリプト）、`configs/`、`docs/`、`results/`、`legacy/`（保管用）。
- `logs/`：終わった実行の log。結果フォルダの外に置く。

## 2. スクリプトの一覧（今のパス → 予定の場所）

**状態の意味**
- **部品**：ほかのスクリプトやテストから import される。移すときは import を書き換える必要がある。
- **現役**：これからの解析で使う。
- **完了**：終わった単発の確認・集計。ほかから import されない。

### 2.1 model/baseline（B1 全体）

| 今のパス | 役割 | 状態 | import される先 | 計画書 | 主な結果フォルダ |
|---|---|---|---|---|---|
| run.py | B1 を 1 回学習・評価して保存する | 部品・現役 | ほぼ全部の解析、structure_search_128、tests | — | 2026-11-09 の B1 |
| inspect_b1.py | 保存済み B1 の係数と波形の整理 | 部品・完了 | loss_breakdown | — | 2026-11-09/181310_b1_inspection |
| loss_breakdown.py | train の損失の、濃度と局面への分解 | 完了 | — | — | 2026-11-09/182329_b1_loss_breakdown |
| audit_checks.py | 最適化の手順の仕様の監査の検算 | 完了 | — | optimization_spec_audit.md | — |

### 2.2 model/voltage（V の側）

| 今のパス | 予定の場所 | 役割 | 状態 | import される先 | 計画書 | 主な結果フォルダ |
|---|---|---|---|---|---|---|
| peak_description.py | peak/ | train の V の、刺激直後の山の記述 | 部品・完了 | peak_representation | peak_representation_plan.md | 2026-11-09/220438_peak_description |
| peak_representation.py | peak/ | 10⁻⁶ の山の、固定状態での表現の診断 | 完了 | — | peak_representation_plan.md | 2026-11-09/221744_peak_representation |
| structure_compare.py | structure/ | 100 ノードの構造比較（T100・S100・S200 など） | 部品・完了 | Ca 系の 3 本、fig5 の 2 本、peak_representation、structure_waveforms、tests | structure_comparison_design.md | 2026-11-09/213015_structure_compare |
| structure_waveforms.py | structure/ | 構造比較の再現波形 | 完了 | — | 同上 | 2026-11-09/215952_structure_waveforms |
| search_compare.py | search/ | 探索方法の比較（Sobol 継続 対 BO） | 部品・完了 | bo_implementation_check、Ca 系の 3 本、structure_compare、structure_search_128_outer | search_comparison_plan.md | 2026-11-09/210707・211018_search_method_smoke |
| bo_implementation_check.py | search/ | BO の実装の確認（Hartmann 関数） | 完了 | — | 同上 | 2026-11-09/210334_bo_implementation_check |

### 2.3 model/voltage/structure128（128 ノードの再検証）

| 今のパス | 予定の場所 | 役割 | 状態 | import される先 | 計画書 | 主な結果フォルダ |
|---|---|---|---|---|---|---|
| structure_search_128.py | search/ | 本探索（current・wide、Sobol・TPE、SVD、外部の β の格子） | 部品・現役（**本探索で実行中**） | 第 3 層の 2 本、beta_bound_checks、solver_accuracy_check、tests | structure_search_128_revision_plan.md | 2026-11-11/153312_structure_search_128（本探索） |
| structure_search_128_collect.py | search/ | 本探索の結果フォルダの集約 | 部品・現役（本探索の最後に実行） | structure_search_128、tests | 同上 | 同上 |
| run_structure_search_128.sh | search/ | 本探索の並列の実行、停止、再開 | 現役（**実行中**） | — | 同上 | 同上 |
| resume_check_compare.py | search/ | 停止・再開の短い確認の照合 | 完了 | — | 同上 | 2026-11-11/132616_resume_check_compare |
| state_diagnostics.py | numerics/ | 第 1 層の状態診断と、β の格子の規則 | 部品・完了 | solver_accuracy_check、beta_bound_checks、tests | 同上 3〜4 節 | 2026-11-11/143539_state_diagnostics |
| solver_accuracy_check.py | numerics/ | 読み出しの解き方（solve・eig・svd）の精度の比較 | 部品・完了 | beta_bound_checks、tests | 同上 5・14 節 | 2026-11-11/143635_solver_accuracy |
| beta_bound_checks.py | numerics/ | β の下限・上端の限定確認 | 完了 | — | 同上 15 節 | 2026-11-11/144516_beta_bound_checks |
| range_budget_diagnostics.py | diagnostics/ | 第 3 層：記録からの再集計（完全性、範囲と予算、境界、β の端） | 現役（本探索の後） | tests | 同上 7・16 節 | 2026-11-11/152617_range_budget_smoke（短い確認） |
| conditional_sections.py | diagnostics/ | 第 3 層：軸ごとの条件付きの断面 | 現役（本探索の後） | tests | 同上 | — |
| structure_search_128_outer.py | outer/ | 外側の評価の旧版（Ca・Pearson・S1 などを含む。snapshot の方法を記録の欄で数える） | 使わない（outer_evaluation_128.py で置き換え） | tests | 同上 | — |
| outer_evaluation_128.py | outer/ | 外側の評価（固定仕様、480 snapshot、MSE と S128 との差） | 部品・現役（**実行は未承認**） | small_beta_check、scale_record_diagnostics、outer_freeze_manifest、tests | outer_evaluation_128_spec.md | — |
| small_beta_check.py | numerics/ | 実際に選ばれた小さい β の限定確認 | 完了 | tests | 同上 | 2026-11-12/002327_small_beta_check |
| scale_record_diagnostics.py | diagnostics/ | input_scale と β* の関係の、記録だけの診断 | 完了 | — | 同上 | 2026-11-12/002826_scale_record_diagnostics |
| search_inner_summary.py | diagnostics/ | 内側の結果の要約表 | 完了 | — | — | 2026-11-11/185250_search_inner_summary |
| outer_freeze_manifest.py | outer/ | 外側の評価の前の凍結 manifest | 完了 | — | 同上 | 2026-11-12/005716_outer_freeze_manifest（正式。004131 は旧版） |
| inner_fold_deltas.py | outer/ | 内側の fold 別の差の表（外側の前に凍結） | 完了 | tests | 同上 | 2026-11-12/005226_inner_fold_deltas |

### 2.4 model/calcium（V → Ca の側）

| 今のパス | 予定の場所 | 役割 | 状態 | import される先 | 計画書 | 主な結果フォルダ |
|---|---|---|---|---|---|---|
| ca_local_diagnostics.py | fit_checks/ | 採用解の Ca の係数の局所の数値診断 | 部品・完了 | ca_aggregated_check、gradient_identity_check | — | 2026-11-09/201112_ca_local_diagnostics |
| ca_aggregated_check.py | fit_checks/ | 集約残差での照合と、1 回の最適化 | 完了 | — | — | 2026-11-09/201853_ca_aggregated_check |
| gradient_identity_check.py | fit_checks/ | 勾配の対応の補足の検算 | 完了 | — | — | 2026-11-09/201950_gradient_identity_check |
| ca_structure_compare.py | structure/ | 共通の Ca 変換を付けた構造比較 | 部品・完了 | Ca 系の 2 本、fig5 の 2 本、structure_search_128_outer、tests | ca_structure_plan.md | 2026-11-09/225309_ca_structure_compare |
| ca_pathway_compare.py | pathway/ | 固定状態での Ca の経路の比較 | 部品・完了 | ca_weight_compare、fig5 の 2 本、tests | ca_pathway_plan.md | 2026-11-10/030740_ca_pathway_compare |
| ca_pathway_summary.py | pathway/ | 経路の比較の集計 | 完了 | — | 同上 | 同上 |
| gate_range_summary.py | pathway/ | gated の採用解のゲートの使用範囲の集計 | 完了 | — | 同上 | 同上 |
| ca_weight_compare.py | weight/ | Ca の学習の濃度の重みの比較 | 部品・完了 | fig5 の 2 本、tests | ca_weight_plan.md | 2026-11-10/162034_ca_weight_compare |
| weight_summary.py | weight/ | 重みの比較の集計 | 完了 | — | 同上 | 同上 |
| weight_interpretation_check.py | weight/ | 重みの比較の解釈の点検 | 完了 | — | 同上 | 同上 |
| ca_stage_a.py | record_cv/ | Ca 段階 A の時間測定と凍結の段 | 完了 | — | ca_record_cv_plan_v4.md・付録 A〜E、ca_stage_a_scope.md | 2026-11-30/ca_stage_a/045928（035128 は失敗） |
| ca_stage_a_score.py | record_cv/ | Ca 段階 A の採点の段 | 完了 | — | 同上 | 2026-11-30/ca_stage_a/180613 |
| ca_stage_a_freeze_check.py | record_cv/ | 凍結の段の結果の確認 | 完了 | — | 同上 | 2026-11-30/ca_stage_a_freeze_check/053038 |
| ca_stage_a_waveforms.py | record_cv/ | 段階 A の再現波形（記述） | 完了 | — | — | 2026-11-30/ca_stage_a_waveforms/183357（183233・183332 はキャプションの誤りで差し替え） |
| ca_stage_a_model_diagrams.py | record_cv/ | 段階 A の Ca の候補の構造の模式図 | 完了 | — | — | 2026-11-30/ca_stage_a_model_diagrams/184027（184016 は矢印の誤りで差し替え） |
| ca_stage_a_model_figure.py | record_cv/ | 段階 A の Ca の候補の構造図（V の方法図と同じ形式） | 完了 | figures/v_method/make_method_figures.py を import | — | 2026-11-30/ca_stage_a_model_figure/190451（190356・190420 は差し替え） |
| ca_stage_a_fold_summary.py | record_cv/ | 段階 A の fold ごとの結果の一覧 | 完了 | — | ca_stage_a_summary.md | 2026-11-30/ca_stage_a_fold_summary/193125 |
| record_cv_fold_layout.py | record_cv/ | 20 fold の内訳の表 | 完了 | — | — | 2026-11-30/record_cv_fold_layout/201254 |
| ca_split_figure.py | record_cv/ | Ca 段階 A の分割の方法図 | 完了 | figures/v_method/make_method_figures.py を import | — | 2026-11-30/ca_split_figure/201802（201743 は見出しの重なりで差し替え） |
| ca_stage_a_report_materials.py | record_cv/ | 段階 A の報告の材料 | 完了 | figures/v_method/make_method_figures.py を import | ca_stage_a_report.md | 2026-11-30/ca_stage_a_report_materials/212230（212158 は接続図の重なりで差し替え） |
| coupled_quick_check.py | record_cv/ | 結合モデルの簡略確認（凍結 V̂_A 駆動、分割セット 1 の 4 fold） | 実装済み・本番未実行 | awa_vca/coupled_model.py、ca_stage_a_score.py・ca_prior_sensitivity.py を import | coupled_quick_check_plan.md | 時間測定のみ 2026-12-01/coupled_quick_check/081607 |
| coupled_search.py | record_cv/ | 結合モデルと比べる相手の第 1 段の探索（split_set 1 で設定を選ぶ） | 完了・部品 | coupled_evaluation.py・coupled_judgment.py が import | coupled_evaluation_plan.md | 2026-12-03/coupled_search/121543 |
| coupled_evaluation.py | record_cv/ | 第 2 段の本評価（22 点 × 20 fold × seed 5） | 完了 | — | coupled_evaluation_plan.md | 2026-12-03/coupled_evaluation/231132 |
| coupled_judgment.py | record_cv/ | 本評価の判定の集計（共通の基準、関門、H1 の 1 本抜き、直接の項の大きさ） | 現役・部品 | null_comparison.py が import | coupled_evaluation_plan.md 3・4・8・9 節 | 2026-12-04/coupled_judgment/014927 |
| null_comparison.py | record_cv/ | 学習平均（帰無）との組比較と、収束の有無による再集計 | 完了・部品 | null_noise_comparison.py が import | null_comparison_plan.md | 2026-12-04/null_comparison/100038 |
| null_noise_comparison.py | record_cv/ | 雑音を除いた帰無（差し引き・平滑化）での帰無比較のやり直し（Fig1D と Fig5AB 案 A・B） | 完了 | — | null_noise_plan.md | 2026-12-04/null_noise_comparison/195204 |
| bound_summary.py | record_cv/ | 本評価の係数の境界への張り付きの一覧（Fig1D・Fig5AB 案 A・B、記述） | 完了 | — | （⑥ の判断材料、利用者の依頼） | 2026-12-04/bound_summary/195753 |
| chi_zm_sensitivity.py | record_cv/ | χ_zm の上限を 1000 に広げた感度確認（main_r3・direct_r3、Fig1D・Fig5AB 案 B） | 完了 | — | chi_zm_sensitivity_plan.md | 2026-12-04/chi_zm_sensitivity/200755 |
| coupled_waveforms.py | record_cv/ | 本評価の再現波形の列挙（段 = モデル、列 = 濃度、V と Ca。記述） | 完了 | — | — | 2026-12-04/coupled_waveforms/101657 |
| v_peak_alignment.py | record_cv/ | Fig1D の V の刺激直後の山を記録ごとに見る（山の時刻をそろえた平均、記述） | 完了 | — | fig5_coupled_plan.md の前段（利用者が承認した進め方の ②） | 2026-12-04/v_peak_alignment/140550 |
| v_drive_decomposition.py | record_cv/ | 結合モデルの V を駆動の 3 項（入力・流入・ブレーキ）の寄与に分ける（保存した係数で順方向に計算し直す、記述） | 完了 | — | 利用者が承認した進め方の ④ | 2026-12-04/v_drive_decomposition/141129 |
| fig5_record_cv_splits.py | transfer/ | Fig5AB の N2（117 記録）の記録単位 CV の分割表（data/fig5_record_cv/） | 完了 | fig5_data.py が import | fig5_coupled_plan.md | data/fig5_record_cv/manifest.json |
| fig5_data.py | transfer/ | Fig5AB の記録の読み込み・分割の選び方・fold のデータ・判定の入力 | 部品 | fig5_coupled_* が import | fig5_coupled_plan.md | — |
| fig5_coupled_search.py | transfer/ | Fig5AB での第 1 段の探索（案 B、r = 3 の 5 モデル） | 現役 | — | fig5_coupled_plan.md | 2026-12-04/fig5_coupled_search/141606 |
| fig5_coupled_evaluation.py | transfer/ | Fig5AB での本評価（案 A・B） | 現役 | — | fig5_coupled_plan.md | 2026-12-04/fig5_coupled_evaluation/ |
| fig5_coupled_judgment.py | transfer/ | Fig5AB の判定・帰無との比較・関門・波形・山の比・Fig1D との並べた表 | 現役 | — | fig5_coupled_plan.md | 2026-12-04/fig5_coupled_judgment/154015 |
| fig5_coupled_waveforms.py | transfer/ | Fig5AB の再現波形の列挙（案 A・B、Fig1D の coupled_waveforms と同じ図・同じ検証の名前） | 完了 | — | fig5_coupled_plan.md 4 節 | 2026-12-05/coupled_waveforms/045609 |
| ca_v_arm_figure.py | record_cv/ | V の各構造に付けた Ca の図 | 完了 | figures/v_method/make_method_figures.py を import | ca_stage_a_report.md | 2026-11-30/ca_v_arm_figure/214416（214355 は凡例のはみ出しで差し替え） |
| ca_stage_a_ca_internals_figure.py | record_cv/ | Ca の段の中身の図 | 完了 | figures/v_method/make_method_figures.py を import | ca_stage_a_report.md | 2026-11-30/ca_stage_a_ca_internals_figure/221916（221835・221858 は差し替え） |
| ca_stage_a_page_data.py | record_cv/ | 報告ページ用の数値 | 完了 | — | — | 2026-11-30/ca_stage_a_page_data/233751 |
| ca_stage_a_waveforms_grid.py | record_cv/ | 25 の組み合わせの再現波形の格子 | 完了 | ca_stage_a_waveforms.py を import | — | 2026-12-01/ca_stage_a_waveforms_grid/062044（取り置きの対応を保つ再現波形の格子・残差の格子・形の格子 3 枚。055443・055509・060850・061551 は前の版） |
| v_waveforms_heldout.py | record_cv/ | V の再現波形の格子（取り置き） | 完了 | ca_stage_a_waveforms.py を import | — | 2026-12-01/v_waveforms_heldout/062448 |
| ca_stage_a_grid_end_split.py | record_cv/ | β が格子の端かで分けた直接 − ゲートつき（記述） | 完了 | — | ca_stage_a_reading_notes.md | 2026-11-30/ca_stage_a_grid_end_split/180658 |

### 2.5 transfer（Fig5）

| 今のパス | 役割 | 状態 | import される先 | 計画書 | 主な結果フォルダ |
|---|---|---|---|---|---|
| fig5_n2_audit.py | Fig5AB の N2 の元時系列の監査 | 完了 | — | fig5_transfer_plan.md | 2026-11-10/233956_fig5_n2_audit |
| fig5_n2_describe.py | Fig1D と Fig5AB の N2 の濃度別の記述 | 部品・完了 | fig5_n2_transfer、fig5_gain_calibration、tests | 同上 | 2026-11-11/000243_fig5_n2_describe |
| fig5_n2_transfer.py | 無調整の予測と Fig5AB の比較 | 部品・完了 | fig5_gain_calibration、tests | 同上 | 2026-11-11/000301_fig5_n2_transfer |
| fig5_gain_calibration.py | パネル共通の観測ゲインの較正 | 部品・完了 | tests | fig5_gain_plan.md | 2026-11-11/012952_fig5_gain_calibration |

## 3. 移すときの注意（未実施）

- **時期**
  - 本探索（153312）が使うファイルは、本探索とその報告の凍結が終わるまで動かさない：structure_search_128.py、structure_search_128_collect.py、run_structure_search_128.sh、run.py、awa_vca/、data/recordings.csv。
  - 外側の評価の前に移す場合は、移した後にもう一度凍結する。
- **方式（案）**
  - `scripts/` 以下をパッケージにする（各フォルダに `__init__.py`）。
  - import を完全な名前に書き換える。例：`import run` → `from scripts.model.baseline import run`
  - 実行は、リポジトリの根から `python -m scripts.<…>` にする。
  - 書き換えるのは import の行と、パスを書いた定数（sh の中のコマンド、CODE_FILES）だけ。計算の中身は変えない。
- **確かめ方**
  - 全テストが通ること。
  - 移した後も、各スクリプトがリポジトリの根からの相対パス（data/、results/、configs/）を、根から実行したときと同じに解決すること。
- **過去の記録**：REPORT に書いたコマンドと code_sha256.csv のパスは、旧パスのまま残る。この表で引けるようにする。

## 4. log

- `logs/2026-11-11/`：state_diagnostics_run.log、solver_accuracy_run.log、beta_bound_checks_run.log（2026-11-11 にルートから移した。どの文書からも参照されていない）。
- `logs/2026-11-11/structure_search_128_run.log`：本探索の log（終了後にルートから移した）。同じ日付に range_budget_diagnostics_run.log、conditional_sections_run.log（/usr/bin/time の出力を含む）。
| `v_metrics.py` | V の評価指標の候補（基準補正、平滑化、E、分母、NRMSE、集約 A・B）。`docs/v_metric_plan.md` |
| `metric_checks.py` | 指標の確認（合成波形の検出・最小検出差、train 48 記録での形の変化・分母・予測 0）。設定 `configs/v_metric_checks.json`、テスト `tests/test_v_metrics.py` |
| `metric_checks_fixed_n.py` | 合成試験の N を固定分母 d_case で計算し直す（M の再生成の一致を確認） |
| `v_metric_freeze.py` | 主指標 N0 の仕様（primary_metric.json）と sha256 の manifest |
| `v_search.py` | 4 濃度 LOCO での V の探索（主指標 N0、5 構造・current・wide、Sobol と Sobol+TPE、1,024 評価）。並列は `run_v_search.sh` |
| `v_search_collect.py` | 探索の集約（snapshot、反復の最良、代表候補、改善の推移、対照） |
| `v_search_rescore.py` | 上位候補の行列 seed 依存の診断（h・β* を固定、再採点用 seed 10 個） |
| `v_search_freeze.py` | 本探索の前の凍結（計画・コード・設定・テストのログ・環境の sha256） |
| `v_search_checks.py` | 探索の完了後の完全性の確認（件数・番号・hash・journal・snapshot と代表候補の再現・凍結の照合）と報告の表。読むだけ |
| `rescore_structure_tables.py` | 再採点の後の表（各構造 − S128、T128-both − T128、代表候補 − 予測 0、上位候補群の要約）。rescore.csv を読むだけ |
| `v_final_eval.py` | 代表候補の 10⁻⁷ での追加評価（`check`：10⁻⁷ を読まない事前の確認、`evaluate`：凍結の後に予測を保存してから 10⁻⁷ を採点）。`docs/v_final_eval_plan.md` |
| `v_final_eval_freeze.py` | 10⁻⁷ の追加評価の前の凍結（写しと sha256、候補・条件の JSON、10⁻⁷ の入力 hash は台帳の記録を写すだけ）。評価はしない |
| `v_structure_report.py` | V の構造比較のレポート（代表候補の LOCO・10⁻⁷ の再現波形、選択済みのパラメータ、3 段階の N0、HTML 用データ）。既存の結果から |
| `awa_vca/parallel_reservoir.py` | 並列の 2 群のリザバー P128（`single_reservoir` を別の seed で 2 回使う、群の間の結合なし） |
| `awa_vca/delay_models.py` | リザバーを使わない遅延入力モデルの特徴（DL：u(t−k)、NL：u(t−k) と u(t−k)²、k = 0..399） |
| `v_nested_compare.py` | 入れ子の LOCO での V の比較（6 構造 ＋ DL・NL、Sobol・TPE、外側の評価と表、`--timing`）。並列は `run_v_nested_compare.sh`。`docs/v_structure_extension_plan.md` |
| `v_nested_synthetic_check.py` | `v_nested_compare.py` の合成データでの通しの確認（実データ・10⁻⁷ を使わない） |

## 5. 削除したスクリプト（2026-12-03、利用者の指示）

検証に直接かかわらないもの（① B1・構造比較・128 ノード、② V の LOCO・10⁻⁷ の評価・山の診断の系列のスクリプト、使い終わった数値照合・時間測定・移行の試し）を作業ツリーから消した。コミット 210aa69 に残っているので、`git show 210aa69:<パス>` で取り出せる。上の表に残る行は、当時の記録として読む。
テストが使う run.py・voltage_numeric_checks.py・metric_checks.py・metric_checks_fixed_n.py と、metric_checks が import する structure_search_128.py・structure_search_128_collect.py・awa_vca/nested_selection.py は残した。

- audit_checks.py
- awa_vca/bo.py
- awa_vca/observation_gain.py
- awa_vca/parallel_reservoir.py
- bo_implementation_check.py
- ca_aggregated_check.py
- ca_local_diagnostics.py
- complex_step_check.py
- convergence_diagnostic.py
- convergence_diagnostic_worker.py
- fig3_audit.py
- fig5_n2_audit.py
- fig5_n2_describe.py
- formal_numeric_checks.py
- gradient_identity_check.py
- inspect_b1.py
- jacobian_richardson_check.py
- loss_breakdown.py
- outer_figures_template.html
- results_layout_migration.py
- run_structure_search_128.sh
- run_v_nested_compare.sh
- run_v_search.sh
- search_compare.py
- structure_compare.py
- tests/test_bo.py
- tests/test_complex_step.py
- tests/test_convergence_diagnostic.py
- tests/test_formal_numeric_checks.py
- tests/test_jacobian_richardson.py
- tests/test_migration.py
- tests/test_structures.py
- tests/test_v_final_eval.py
- tests/test_v_final_eval_freeze.py
- tests/test_v_nested_compare.py
- tests/test_v_search.py
- v_aligned_target.py
- v_ca_joint_alignment.py
- v_ca_peak_alignment.py
- v_final_eval.py
- v_final_eval_freeze.py
- v_metric_freeze.py
- v_nested_compare.py
- v_nested_freeze.py
- v_nested_synthetic_check.py
- v_peak_alignment_figure.py
- v_peak_stability.py
- v_search.py
- v_search_checks.py
- v_search_collect.py
- v_search_freeze.py
- v_search_rescore.py
- v_stage_a_waveforms.py
- v_stage_c_waveforms.py
- v_structure_report.py
