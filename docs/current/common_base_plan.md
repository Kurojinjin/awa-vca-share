# 共通の土台の整理と、結合モデルの 2 つの区切りのブランチ（計画 第 1 版、2026-12-10）

- 読み手：利用者（合意のため）。
- 利用者の決定（2026-12-10）：ブランチは「記録として区切る」ためのもの（今後の開発は main で続ける）。開始点 4 の区切りには 12-09 の代表解の選び方の確認まで入れる。共通の土台は「部品を awa_vca に寄せる」。

## 1. 順番：ブランチを先に切り、整理は main で後から行う（提案）

- ブランチの目的は記録なので、ブランチには結果を実際に出したコードをそのまま置く。凍結の manifest と各 config.json の sha256 は、そのコードとだけ一致する（coupled_update.py は 41 か所、coupled_judgment.py は 33 か所の記録に載っている）。
- 整理したコードは結果を出していないので、整理の後にブランチを切ると、記録としての照合ができない。
- このため次の順にする。履歴は「開始点 4 の区切り ⊂ 開始点 64 の区切り ⊂ main（整理後）」の一本の線になり、共通の土台（awa_vca/、data の構築、configs、tests）は 3 つすべてに入る。

| 段 | 場所 | 中身 |
|---|---|---|
| 1 | main にコミット 1 | 12-09 の代表解の選び方の確認（representative_rule_*、coupling_scale_check、構成図、code_map の作り直し）と、その結果・文書 |
| 2 | ブランチ `coupled-4start` | コミット 1 を指す（開始点 4 の評価とその確認の記録） |
| 3 | main にコミット 2 | 開始点 64 の確認（search_*、tests/test_search_sufficiency.py、12-09 夜〜12-10 の結果・文書、EGL-19 の計画） |
| 4 | ブランチ `coupled-64start` | コミット 2 を指す |
| 5 | main | 共通の土台の整理（2 節）。各ブランチは変えない |

- ブランチ名は中身の分かる名前にした（会話での呼び名 Ver.1・Ver.2 は使わない規則のため）。handoff には「Ver.1 = coupled-4start、Ver.2 = coupled-64start」と対応を 1 行書く。
- push はしない（頼まれたときだけ）。

## 2. 整理の実装の仕様（第 2 版、2026-12-10。範囲は docs/current/code_retention_plan.md 9 節の利用者の判断）

全体の規則：数式・既定値・乱数・出力の形は変えない（移すだけ）。旧い名前を残す互換層は作らない（import をすべて書き換える）。awa_vca からルートのスクリプトを import しない。awa_vca/output.py・check_folder.py・data/source/・results/ は変えない。

### 2.1 awa_vca に移す部品

| 移すもの | 今の場所 | 移す先 |
|---|---|---|
| V の評価指標（ファイルごと、git mv） | v_metrics.py | awa_vca/v_metrics.py |
| 時間と濃度の定数 FS・PRE・WINDOW・T・T_PRE・FOUR・ALL_C・FOUR_INDEX・SPLITS、小さな計算 pre_slope・rms・spread | concentration_weight_check、beta_scale_check | awa_vca/timebase.py |
| 主成分の読み出しの部品 reservoir_states・features・inner_curve と β の格子 BETAS | pc_readout_reconstruction、beta_scale_check | awa_vca/pc_readout.py（BETAS は import の時に設定ファイルを読まない形にする：関数で返す。値は同じ） |
| Fig1D の記録の読み込み load と PRE | v_ca_record_covariation | awa_vca/record_load.py |
| リッジの部品 gram_terms・solve_readout・design_matrix・ridge_svd（と、それらが使うもの） | awa_vca/train.py | awa_vca/ridge_readout.py |
| 評価の窓 PHASES・PEAK_WINDOW・_frames・features | awa_vca/evaluate.py | awa_vca/waveform_features.py の中へ |
| 訓練側の記録の読み込み load_train | structure_search_128 | awa_vca/record_load.py |
| matplotlib の準備 _pyplot | awa_vca/plot.py | awa_vca/waveform_figures.py（pyplot） |
| 早い山の比 early_ratio | train_side_fit | optimization_budget_check の中へ（使うのはここだけ） |

- fig5_data は coupled_search・coupled_judgment を import するので、awa_vca には移さない（ルートに残し、借りている定数の import だけを書き換える）。
- coupled_search・coupled_judgment・coupled_evaluation の関数は、スクリプト同士の import として残す。
- beta_scale_check・concentration_weight_check・v_ca_record_covariation の本体は残し、移した部品を awa_vca から import する形にする（前 2 本を消すかは後で決める）。

### 2.2 波形の図のモジュール awa_vca/waveform_figures.py

- coupled_waveforms の train_means・fold_summary・draw と、matplotlib の準備 pyplot を置く。短い関数で、モードの引数や登録の仕組みは作らない。
- 使う側：coupled_waveforms・fig5_coupled_judgment・fig5_coupled_waveforms・search_coverage_waveforms。v_waveform_figures_en・model_structure_figures_en・model_architecture_ml・metric_checks は pyplot だけを使う。
- 出力の PNG が整理の前と画素単位で一致する範囲で共通にする。一致しない共通化はしない。

### 2.3 消すもの（docs/current/code_retention_plan.md 3.2 の 43 本、B1 固有のもの）

- 3.2 の 43 本（ca_split_figure … pc_readout_reconstruction）。
- B1 固有：run.py、structure_search_128.py、structure_search_128_collect.py、awa_vca/model.py・train.py（リッジの部品を移した後）・evaluate.py（窓を移した後）・nested_selection.py・plot.py（pyplot を移した後）、B1 と構造探索だけが使う configs・シェルスクリプト。
- 消したスクリプトだけを試すテスト（tests/test_model.py、test_v_peak_alignment、test_chi_zm_sensitivity、test_h2_peak_checks など）。移した部品を試す部分は残し、import を直す。
- 消したものの一覧 docs/current/removed_code.md：名前、目的 1 行（docstring の 1 行目）、出した結果フォルダ（分かるもの）、取り出し方 `git show coupled-64start:<パス>`。
- README の「run.py と output.py は移行前の形のまま使う」の記述を、「run.py は 2026-12-10 に main から消した（coupled-64start にある）。output.py は凍結の manifest に入っているので変えない」に直す。
- スクリプトの中の、sha256 を記録するコードの一覧（CODE_FILES など）は、新しいパスに書き換える。

## 3. 確認（整理の後、コミットの前）

1. pytest がすべて通る。
2. 静的な確認：残るすべての .py の import が解決できる（ast で import を拾い、モジュールが存在するか）。awa_vca がルートのスクリプトを import していない。消した名前・移した名前の旧い import が残っていない。
3. 同じ結果になることの確認：coupled-64start の git worktree（scratchpad）と整理後の木で、同じスクリプトを同じ入力で回し、出力の CSV（config.json の sha256・パス・時刻を除く）と PNG（画素）が一致することを確かめる。
   - 結果は results に書かない：check_folder.RESULTS を scratchpad に向ける小さな起動の補助を scratchpad に置く。入力の results と data/source は読むだけのリンク。
   - 対象：coupled_judgment（Fig1D）、fig5_coupled_judgment、null_comparison、null_noise_comparison、ca_readout_judgment、coupled_waveforms・fig5_coupled_waveforms・search_coverage_waveforms（PNG）、search_coverage_check --smoke（当てはめの経路）、v_ca_record_covariation、data_properties、metric_checks（時間がかかりすぎる場合は報告して除く）。
   - 一致しなければ止めて報告する。
4. code_map.md（手書き）・code_dependencies.md（code_map_tables.py で作り直す）・README の構成の表を直す。

- 実装は implementer に渡し、差分と確認の結果を主が確かめてから利用者に報告する。コミットは利用者の確認の後。

## 4. awa_vca の中の階層（2026-12-10 利用者が合意。2〜3 節の実装と確認の後の第 2 段）

利用者の希望（2026-12-10）：awa_vca の中も階層を持たせる。2〜3 節の平らな移動と再現の確認が終わってから、同じ確認の手順で行う。

今の import の向き（コミット 07619931 で確認）は一方向にそろっていて、次の層に分けられる：基盤 → リザバー → V → 記録 CV → Ca → 結合。

```
awa_vca/
 ├ check_folder.py, output.py   … 動かさない（CLAUDE.md が名前で指し、output.py は凍結の manifest にある）
 ├ base/       data, timebase, record_load, ridge_readout, waveform_features
 ├ reservoir/  reservoir, single_reservoir
 ├ voltage/    passive_voltage, amplification, stability, delay_models, tandem_readout, filter_readout, metrics（今の v_metrics）
 ├ record_cv/  data, objective, scoring, tasks, voltage_fit, pc_readout   （record_cv_ の接頭辞を外す。voltage_fit と pc_readout は record_cv_objective・record_cv_scoring を import するのでこの層。pc_readout は 2026-12-10 の確認で、利用者が案 A として決めた）
 ├ calcium/    kinetics（今の calcium.py）, prior_sensitivity, data, exp_drive, linear_drive, stage_a_inputs, stage_a_scoring
 ├ coupled/    update, direct, voltage_brake, readout_state
 └ figures/    waveforms（今の waveform_figures）
```

- 規則：下の層は上の層を import しない（base ← reservoir ← voltage ← record_cv ← calcium ← coupled。figures は base だけを使う）。tests/test_layers.py で、ast で import を拾って向きを確かめる。
- 接頭辞を外すのは、パッケージ名と重なるため（例：`from awa_vca.coupled import update as cu`）。
- 先に消す（2026-12-10 利用者の判断）：テストからしか使われなくなった ca_power_synthesis、ca_stage_a、coupled_model、record_cv_outer、direct_ca_inner、direct_ca と、それらを使うテスト（関数単位で消し、残るテストはそのまま）、configs/coupled_quick_check.json・coupled_stage0_timing.json。
- 確認は 3 節と同じ（pytest、静的な import の確認、旧い木との出力の一致）。

## 5. ルートのスクリプトを analyses/ の系列ごとのフォルダに分ける（2026-12-10 利用者が案 B を選択）

利用者の判断：ルートの 33 本を、系列ごとのサブパッケージに分ける。実行は `python -m analyses.<系列>.<名前> …`。部品を awa_vca に寄せる大きな変更（案 C）はしない。

| フォルダ | 旧 → 新 |
|---|---|
| analyses/splits/ | record_cv_splits → fig1d、fig5_record_cv_splits → fig5 |
| analyses/data_description/ | data_properties → properties、v_ca_record_covariation → v_ca_covariation、beta_scale_check、concentration_weight_check |
| analyses/v_metric/ | metric_checks → checks、metric_checks_fixed_n → checks_fixed_n |
| analyses/coupled_fig1d/ | coupled_search → search、coupled_evaluation → evaluation、coupled_judgment → judgment、null_comparison、null_noise_comparison、coupled_waveforms → waveforms |
| analyses/coupled_fig5/ | fig5_data → data、fig5_coupled_search → search、fig5_coupled_evaluation → evaluation、fig5_coupled_judgment → judgment、fig5_coupled_waveforms → waveforms |
| analyses/readout_stage3/ | ca_readout_state → state、ca_readout_judgment → judgment、prediction_timing |
| analyses/search_checks/ | optimization_budget_check → optimization_budget、representative_rule_sensitivity、representative_rule_comparison、search_coverage_check → coverage、search_reference_check → reference、search_sufficiency_summary → sufficiency_summary、search_coverage_waveforms → coverage_waveforms |
| analyses/thesis_figures/ | model_structure_figures_en → model_structure_en、model_architecture_ml、v_waveform_figures_en → v_waveforms_en |
| ルートに残す | code_map_tables.py（道具） |

- 記述用の data_properties が部品になっている箇所（prediction_timing・optimization_budget_check が使う frames・PEAK_WINDOW・peak_of・t50・smooth・SIGMAS・PEAK_SIGMA と、それらが使うもの）は、awa_vca/base/response_timing.py に移す（数式・値は変えない）。
- run_folder に渡す検証の名前は変えない（results の並びは今と同じ）。
- スクリプトの中のパスの文字列（sha256 を記録する一覧、figures/v_method への相対パス、__file__ からの相対パス）を新しい場所に合わせる。docstring の「使い方」は `python -m` の形に直す。
- import の向き：analyses は awa_vca を import してよい。awa_vca は analyses を import しない（tests/test_layers.py に足す）。analyses の中の系列どうしの import は今の依存のまま許す。
- 旧 → 新の対応表を docs/current/removed_code.md に置く（過去の REPORT・計画書・handoff の古いコマンドは直さず、ここから辿る）。README・code_map.md・code_dependencies.md（code_map_tables.py が analyses/ を扱うように直す）を新しいパスに直す。
- 確認は 3 節と同じ（pytest、静的な import の確認、旧い木との 12 対象の出力の一致）。
