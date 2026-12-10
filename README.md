# awa-vca

AWA ニューロンの V（paQuasAr3）と Ca（GCaMP6f）の応答を、固定リザバーと低次元の V–Ca 結合で予測する修論用のリポジトリ。
現在のモデルは B1（gated_ca_v1）。研究方針は [docs/research.md](docs/research.md)、進捗と未決事項は [docs/handoff.md](docs/handoff.md)、作業の規則は [.claude/CLAUDE.md](.claude/CLAUDE.md)。
2026-11-09 に旧リポジトリ `/data/Users/kuroki/JintoKuroki_MRC` から、修論に直接関わる部分だけを抜き出した。

## 計算の流れ（B1）

```
刺激 u (600,)                         data.stimulus        u[k] = (log10 c + 10)·1[200 ≤ k ≤ 399]
  → 固定 RS → RV  xS, xV (600, 100)   reservoir.run        xS[k] = (1−αS) xS[k−1] + αS tanh(WS xS[k−1] + Win u[k])
                                                            xV[k] = (1−αV) xV[k−1] + αV tanh(WV xV[k−1] + WVS xS[k])
  → V̂ = xV wV                         model.predict        切片なし、skip なし
  → φ = sigmoid((V̂ − θ)/σ)            calcium.gate
  → J = G0 φ                           model.predict_calcium
  → C[k] = aC C[k−1] + τC(1−aC) J[k]   calcium.accumulate   aC = exp(−dt/τC)
  → y[k] = aK y[k−1] + (1−aK) C[k]     calcium.observe      aK = exp(−dt/τK)、τK = 0.4 s
  → F̂Ca = y − y_rest                   C・y は基礎状態 τC G0 φ(0) から始める
```

学習（`awa_vca/train.py`、train の記録だけ）：
1. wV をリッジで解く。β は、train の濃度を 1 つずつ外す検証で選ぶ。
2. その V̂ から θ・σ・G0・τC を推定する。有界の非線形最小二乗で、開始点は Sobol の 16 点。

予測は刺激だけから作り、実測の V・Ca は使わない。

## 構成

本探索の仕様と根拠は `docs/structure_search_128_spec.md`。コードの層と検証の系列ごとの結果の受け渡しは `docs/code_map.md`（手書き）、スクリプトごとの import と実行フォルダの間の参照の全表は `docs/code_dependencies.md`（`python code_map_tables.py` で作り直す生成物）にある（2026-12-09。11-11 の移動案と旧版は `docs/history/code_map_2026-12-07.md`）。終わった実行の log は `logs/` に置く。

| パス | 中身 |
|---|---|
| `awa_vca/data.py` | 記録の読み込み（`data/recordings.csv` に載った行だけ）、刺激 |
| `awa_vca/reservoir.py` | 固定行列の生成と RS・RV の更新 |
| `awa_vca/calcium.py` | ゲート、蓄積・除去、観測フィルタ K、基礎状態 |
| `awa_vca/model.py` | モデル（固定行列、wV、Ca の係数、τK）、予測、保存と読み込み |
| `awa_vca/train.py` | V の読み出し（リッジ、β の選択）、Ca の係数の推定 |
| `awa_vca/evaluate.py` | 指標、局面別の残差、train の平均から作る参照 |
| `awa_vca/plot.py` | 図 |
| `run.py` | 1 回の学習・評価・保存 |
| `inspect_b1.py` | 保存済みの pilot・search_selected の係数と波形を確認用に整理する（学習しない） |
| `ca_local_diagnostics.py` | 保存済みの採用解の Ca 係数の局所数値診断（差分ヤコビアン、勾配、最適性、特異値。最適化しない） |
| `ca_aggregated_check.py` | 集約残差 √n_c(予測 − 条件平均) での恒等式の検算と、保存解からの 1 回の最適化（train のみ） |
| `gradient_identity_check.py` | 勾配の対応 J_aggᵀr_agg = Jᵀr の補足検算 |
| `awa_vca/bo.py` | ベイズ最適化の部品（GP の当てはめ、EI、次の点の提案） |
| `search_compare.py` | リザバー 4 変数の探索方法の比較（Sobol 継続 対 BO。計画は `docs/search_comparison_plan.md`） |
| `bo_implementation_check.py` | BO の探索ループの実装確認（Hartmann 関数） |
| `awa_vca/single_reservoir.py` | 単一のリザバー（構造比較の対照） |
| `structure_compare.py` | 基本構造の比較（T100・S100・S200、補助 T100-both・T100-tied。設計は `docs/structure_comparison_design.md`） |
| `structure_waveforms.py` | 構造比較の再現波形（外した濃度の予測を、選んだ h*・β* で作り直して図にする） |
| `peak_description.py` | train 4 濃度の V の刺激直後の山の記述（個体ごとの山の高さ・時刻、学習なし） |
| `peak_representation.py` | 10⁻⁶ の山についての、固定状態での表現の診断 A〜C（読み出しだけ解き直す） |
| `ca_structure_compare.py` | 共通の現行 Ca 変換を付けた構造比較（外した濃度の Ca を評価。計画は `docs/ca_structure_plan.md`） |
| `ca_pathway_compare.py` | 固定状態での Ca 経路の比較（gated・指数駆動・線形駆動・K 付き直接 Ca。計画は `docs/ca_pathway_plan.md`） |
| `ca_pathway_summary.py` | Ca 経路の比較の本実行の集計（summary_*.csv。新しい推定はしない） |
| `gate_range_summary.py` | gated の採用解のゲートの使用範囲（z・φ・log A）と、σ 下限・内部の解の並びの集計（保存列だけ。新しい推定はしない） |
| `ca_weight_compare.py` | Ca の学習の濃度の重み（個体等重み 030740 と濃度等重み）の比較（計画は `docs/ca_weight_plan.md`） |
| `weight_summary.py` | Ca の重みの比較の本実行の集計（summary_*.csv。新しい推定はしない） |
| `weight_interpretation_check.py` | Ca の重みの比較の解釈の点検の集計（check_*.csv。総重み、解の種類の切り替わり、局所解への依存、濃度ごとの誤差の割合。新しい推定はしない） |
| `fig5_n2_audit.py` | Fig5AB の N2 の元時系列の監査（hash、xlsx との一致、正規化の窓、重複、個体か平均か、V–Ca の列対応。モデルは使わない） |
| `data/build_fig5_recordings.py` | Fig5AB の N2 の対応表（`data/fig5_recordings.csv` は 4 濃度・role = transfer、`data/fig5_no_stimulus.csv` は濃度 0）。学習の対応表には入らない |
| `fig5_n2_describe.py` | Fig1D と Fig5AB の N2 の濃度別の特徴量と、パネルの比の bootstrap（モデルなし） |
| `fig5_n2_transfer.py` | 保存済みの held の予測（Ca）と、作り直した V̂ を、Fig5AB の N2 の平均波形と比べる（無調整、新しい推定なし） |
| `fig5_gain_calibration.py` | Fig5AB へのパネル共通の観測ゲイン（V・Ca 別の非負の 1 つの倍率）の較正。既存の解を再構成し、外側の train3 の Fig5 で倍率を決めて held に当てる（純粋関数は `awa_vca/observation_gain.py`） |
| `loss_breakdown.py` | 保存済みの予測で、train の損失を濃度・局面に分解する（学習しない） |
| `ca_stage_a.py` | Ca 段階 A の時間測定と凍結の段（外側評価の Ca を読まずに当てはめ、予測と台帳を固定する）。部品は `awa_vca/ca_stage_a.py`・`ca_stage_a_inputs.py`、設定は `configs/ca_stage_a.json`、計画は `docs/ca_record_cv_plan_v4.md` と付録 A〜E、範囲は `docs/ca_stage_a_scope.md` |
| `ca_stage_a_score.py` | Ca 段階 A の採点の段（台帳を照合してから外側評価の Ca を読み、分類・一致・参照・報告を作る）。部品は `awa_vca/ca_stage_a_scoring.py` |
| `ca_stage_a_freeze_check.py` | 凍結の段の結果の確認（台帳・予測の数・NaN・行数・逸脱・境界解。新しい計算なし、外側評価の Ca を読まない） |
| `ca_stage_a_waveforms.py` | Ca 段階 A の再現波形（採点の後の探索的な記述。凍結の予測と外側評価の Ca を描くだけ。図の文言は英語。判定には使わない） |
| `ca_stage_a_model_diagrams.py` | Ca 段階 A の 5 候補（直接 Ca・線形・整流版・ゲートつき・exp）の構造の模式図（データ・当てはめなし。図の文言は英語） |
| `ca_stage_a_model_figure.py` | Ca 段階 A の候補の構造図（V の方法図 `figures/v_method/make_method_figures.py` の図 1 と同じ形式・日本語。部品はそこから import。計算なし） |
| `ca_stage_a_fold_summary.py` | Ca 段階 A の fold ごとの結果の一覧（採点と凍結の表を並べ直すだけ）。まとめは `docs/ca_stage_a_summary.md` |
| `record_cv_fold_layout.py` | 記録単位 CV の 20 fold の内訳の表（分割表を並べ直すだけ。V・Ca は読まない） |
| `ca_split_figure.py` | Ca 段階 A の分割の方法図（V の方法図の図 2 と同じ形式。b は分割表の実際の割り当て） |
| `ca_stage_a_report_materials.py` | Ca 段階 A の報告 `docs/ca_stage_a_report.md` の材料（V からの引き継ぎの表、接続図、fold ごとの結果の図） |
| `coupled_quick_check.py` | 結合モデル（V と Ca が同じ m・q を通る）の簡略確認（駆動 = 凍結 V̂_A、分割セット 1 の 4 fold、探索的）。第 1 段 = 帰還なし、`--stage 2` = 帰還あり。部品は `awa_vca/coupled_model.py`、設定は `configs/coupled_quick_check.json`、計画は `docs/coupled_quick_check_plan.md` |
| `ca_v_arm_figure.py` | V の各構造（腕 A〜D2）に Ca をどう付けたかの図（V の方法図のパネル ＋ 付けた Ca。計算なし） |
| `ca_stage_a_ca_internals_figure.py` | Ca の段の中身の図（変数・更新式・係数・単位。計算なし） |
| `ca_stage_a_page_data.py` | Ca 段階 A の報告ページ用の数値（scores.csv から 25 の組み合わせ × 20 fold の J を並べ直すだけ） |
| `ca_stage_a_waveforms_grid.py` | V 5 構造 × Ca 5 候補（25 の組み合わせ）の再現波形の格子（採点の後の記述。部品は ca_stage_a_waveforms.py） |
| `v_waveforms_heldout.py` | V の再現波形の格子（取り置きの対応を保つ。V の凍結 V̂ と fold ごとの外側評価の V′ を 20 fold で同じように集約。新しい当てはめなし） |
| `ca_stage_a_grid_end_split.py` | 直接 Ca の β が格子の端の fold とそうでない fold に分けた、直接 − ゲートつきの数（採点の後の記述。判定には使わない。`docs/ca_stage_a_reading_notes.md` の 2 節） |
| `docs/b1_parameters_weights.md` | B1 の係数と、学習・選択・評価での重みづけのまとめ |
| `configs/pilot.json` | 凍結した pilot の設定。β は train 内で選ぶ |
| `configs/search_selected.json` | 旧リポジトリの探索で選ばれた組（候補 1）。β = 10 で固定 |
| `tests/test_model.py` | 基本テスト |
| `tests/test_migration.py` | 旧 checkpoint からの予測・指標が旧版と完全に一致するか |
| `data/` | 実測データの保管と台帳（下記） |
| `awa_vca/output.py` | 結果フォルダの作成と、日付フォルダの README.md への記録 |
| `results/YYYY-MM-DD/<検証の名前>/HHMMSS/` | 実行結果（下記）。2026-11-17 までは `results/YYYY-MM-DD/HHMMSS_<実行内容>/` |
| `docs/research.md` | 研究方針 |
| `legacy/` | 保管用。新しいコードからは読まない（下記） |

## 実行

環境は conda の `RC`（Python 3.9、numpy 1.26.4、scipy 1.13.1、pandas 2.2.3、matplotlib 3.9.2、scikit-learn 1.5.2）。リポジトリの根から実行する。

```
python -m pytest                              # テスト（数秒）
python run.py configs/pilot.json              # 約 10 s
python run.py configs/search_selected.json
```

`results/YYYY-MM-DD/HHMMSS_<config 名>/`（実行開始時の JST）に次のものを保存する。既にあるフォルダには書かない。
日付フォルダ直下の `README.md` に、開始時刻・結果フォルダ・目的・状態（実行中 → 完了 / 失敗）の一覧が自動で残る。`inspect_b1.py`・`loss_breakdown.py`・`audit_checks.py` も同じ形式で保存する。`run.py` と `awa_vca/output.py` は凍結の manifest に入っているので、この移行前の形のまま使う。新しいスクリプトは `awa_vca/check_folder.run_folder`（`results/YYYY-MM-DD/<検証の名前>/HHMMSS/`）を使う。

| ファイル | 中身 |
|---|---|
| `config.json` | 使った設定 |
| `recordings.csv`、`data_sha256.csv` | 使った記録と、読んだ CSV の hash |
| `model/` | 固定行列、wV、Ca の係数、τK |
| `predictions.npz` | 濃度ごとの V̂、φ、J、C、y、F̂Ca |
| `metrics.csv`、`phase_residuals.csv`、`references.csv` | 指標、局面別の残差、train の平均から作った参照 |
| `beta_selection.csv`、`calcium_starts.csv` | β の選択の表。Ca 推定の開始点ごとの解（終了状態と、境界に張り付いた係数を含む） |
| `figures/` | V と Ca の実測と予測、Ca の段の中間量 |
| `environment.json` | 版と git の状態 |
| `REPORT.md` | 短い報告 |

## データ

**保管する対象と、使う対象を分けている。**

- 保管：`data/source/` に、実測データを元の構成と内容のまま全部置く（678 ファイル、5.8 GB、git 管理外、書き込み禁止）。
  - 中身は旧リポジトリの `input/` と `data/raw/` を、そのまま複製したもの。
  - 全ファイルの path・サイズ・SHA-256・系統は [data/source_manifest.csv](data/source_manifest.csv) にある。作り直しと照合は `python data/build_source_manifest.py legacy/DATA_SHA256SUMS_before_move.txt` で行う（移行前の hash と 1 つでも食い違えば止まる）。
  - 原本は旧リポジトリにも残っている。
- 使用：B1 が読むのは、[data/recordings.csv](data/recordings.csv) に載った Fig1D N2 の 64 記録だけ。
  - 濃度ごとの個体数：10⁻⁹ が 8、10⁻⁸ が 16、10⁻⁷ が 16（test）、10⁻⁶ が 8、10⁻⁵ が 16。
  - 作り直しは `python data/build_recordings.py`。
  - 読む前に、各 CSV の hash を台帳と照合する。フォルダに他のデータがあっても、学習・評価には入らない。
- Fig1D の CSV（`input/Original_Data_csv/`）は、配布された xlsx（`input/Original_Data/`）を CSV に変換した生成物で、原本そのものではない。中身は著者が前処理した F/F0 である（V は SSA で褪色補正済み、Ca は補正なし）。
- V と Ca は、同じ列番号で対応させている。個体 ID と記録日は公開データに無い（`unknown`）。
- 派生データ（`input/data_*.json`、`data*.csv` など前任者の学習用ファイル）は、実測の代わりに使わない。新しい派生データを作るときは、`data/source/` の外に置く。

### 将来の解析の候補（loader はまだ無い）

| データ | 所在（`data/source/` の下） | 注意 |
|---|---|---|
| Fig5AB N2・odr-3（gpa-4p、刺激なしを含む） | `input/Original_Data_csv/Figure5/Figure5AB/` | 主解析への共同利用を検討中。Fig1D とはパネルの倍率が 2〜3 倍違う |
| Fig3 の 3 連続刺激（odr-10p） | `input/Original_Data_csv/Figure3/` | 主実験 2（反復刺激）の候補。プロモータは Methods の規則から導いたもの |
| Fig2 の高速記録（ZC334.13p、250 Hz、10⁻³〜10⁻⁹） | `input/Original_Data_csv/Figure2/` | 10⁻³・10⁻⁴ は独立に扱う。撮影速度が違う |
| Fig4A・4B・4C の変異体（egl-19、unc-2、osm-9）と同じパネルの N2 | `input/Original_Data_csv/Figure4/` | 濃度は 10⁻⁶（元データの関係教授に確認、2026-10-01）。Fig4A の N2 は V–Ca の列対応が弱い |
| Fig1E（gpa-4p、N2・odr-10） | `input/Original_Data_csv/Figure1/Figure1E/` | 濃度不明。最終確認まで使わない。odr-10 の Ca ファイル名は規則外（`odr-10-GCaMP.csv`） |
| S2A（順応後）・S2B（pyrazine） | `input/QIR_7183604/extracted/.../Supplemental Figure2/` | xlsx のみ |
| lab_2021（研究室の連続刺激の記録） | `input/data_Q/`（V）、`input/data_G/`（Ca） | 公開物に無く、再入手できない。取得経緯の記録が無い |
| Liu et al. 2018（外部の電気生理） | `raw/external/liu2018/` | 電流固定の膜電位と別の Ca 撮像。同時の光学計測ではない |

## 移行の照合（2026-11-09）

- **データ**：678 ファイルの一覧、サイズ、SHA-256 が、移行前と旧リポジトリの原本の両方と一致した。
- **対応表**：64 記録のファイル、列、train/test の割当が、旧 manifest と一致した。
- **保存済み checkpoint**（`tests/test_migration.py`）：次の 3 点が、旧版と完全に一致した。
  - 固定行列（config から作り直したもの）
  - 5 濃度の V̂、φ、J、C、y、F̂Ca
  - 旧版の指標（metrics.csv、final_test.csv）
- **再学習**（`run.py`）：
  - search_selected は、旧 `final_seed20261109` と、係数も予測も完全に一致した。
  - pilot は、V の読み出しの解き方を「個体を縦に並べた系」から「濃度ごとのグラム行列」に変えた（search_selected と同じ解き方）。そのため次の差が出る。
    - wV：相対差 1.3e-11
    - Ca の係数：相対差 最大 4.9e-8
    - F̂Ca：相対差 最大 1.2e-7（5 濃度で）
    - V̂：相対差 最大 5.9e-13
    - β と、境界に張り付く係数（G0）は同じ。

## legacy/（保管用）

| パス | 中身 |
|---|---|
| `legacy/awa/`、`legacy/experiments/`、`legacy/tests/` | 旧版のコードを無変更で複製したもの（`awa/vca/plotting.py` だけ、複製の際に追加） |
| `legacy/old_output/` | 旧リポジトリの `output/reservoir_ca_b1/`。checkpoint、予測、指標。照合に使う |
| `legacy/rerun_stopped_20261109/` | 複製直後に旧パイプラインを再実行した出力。選択後の段階の手前で止めた |
| `legacy/tools/compare_outputs.py` | 出力フォルダの数値の照合スクリプト |
| `legacy/DATA_SHA256SUMS_before_move.txt` | データを `data/source/` へ移す前の hash |

旧版の計画・報告（Report A・B、探索の Report）、レビューの記録、旧 docs は、旧リポジトリの `results/reservoir_ca_b1/` と `docs/` にある。
