# awa-vca

AWA ニューロンの V（paQuasAr3）と Ca（GCaMP6f）の応答を、固定リザバーの主成分を入力とする結合モデル（V と Ca が同じ流入 q を通る）で説明する修論用のリポジトリ（提出 2027 年 1 月末）。
研究方針は [docs/current/research.md](docs/current/research.md)、文書の索引は [docs/README.md](docs/README.md)、進捗と未決事項は [docs/current/handoff.md](docs/current/handoff.md)、作業の規則は [.claude/CLAUDE.md](.claude/CLAUDE.md)。
2026-11-09 に旧リポジトリ `/data/Users/kuroki/JintoKuroki_MRC` から移した。

## 記録のブランチ

結果を出したコードをそのまま残すため、区切りごとにブランチを切っている（push していない）。main はその後に整理した（2026-12-10）。

| ブランチ | 中身 |
|---|---|
| `coupled-4start` | 開始点 4 の本評価と、12-09 の代表解の選び方の確認まで |
| `coupled-64start` | 開始点 64 の探し方の確認まで。main から消したスクリプト（B1、V の記録単位 CV、Ca の段、単発の確認・図）はここにある。一覧と取り出し方は [docs/current/removed_code.md](docs/current/removed_code.md) |

## 構成

コードの層と系列ごとの結果の受け渡しは [docs/current/code_map.md](docs/current/code_map.md)（手書き）、import と実行フォルダの間の参照の全表は [docs/current/code_dependencies.md](docs/current/code_dependencies.md)（`python code_map_tables.py` で作り直す生成物）。

```
analyses/                   系列ごとのスクリプト（下の一覧）
awa_vca/                    部品（下の層は上の層を import しない。tests/test_layers.py で確かめる）
 ├ check_folder.py          結果フォルダ results/YYYY-MM-DD/<検証の名前>/HHMMSS/ の作成と README への記録（run_folder）
 ├ output.py                凍結の manifest に入っているので変えない（移行前の形の結果フォルダ用）
 ├ base/                    data（記録と刺激）、timebase（時間と濃度の定数）、record_load、ridge_readout、waveform_features、response_timing（t50・山の読み取り）、markdown
 ├ reservoir/               reservoir、single_reservoir
 ├ voltage/                 passive_voltage、amplification、stability、delay_models、tandem_readout、filter_readout、metrics（V の評価指標）
 ├ record_cv/               data、objective、scoring、tasks、voltage_fit、pc_readout（記録単位 CV の分割・目的関数・採点、主成分の読み出し）
 ├ calcium/                 kinetics、prior_sensitivity、data、exp_drive、linear_drive、stage_a_inputs、stage_a_scoring
 ├ coupled/                 update（結合モデル）、direct、voltage_brake、readout_state（比べる相手と段階 3）
 └ figures/                 waveforms（観測と予測の波形の図、matplotlib の準備）
```

スクリプトは `analyses/<系列>/` の下（32 本）。リポジトリの根から `python -m analyses.<系列>.<名前> …` で実行する（例：`python -m analyses.coupled_fig1d.judgment configs/coupled_judgment.json results/2026-12-03/coupled_evaluation/231132`）。`analyses` は `awa_vca` を import してよく、`awa_vca` は `analyses` を import しない（tests/test_layers.py）。旧い名前との対応は [docs/current/removed_code.md](docs/current/removed_code.md)。

| 系列（`analyses/` の下） | スクリプト |
|---|---|
| `splits/` 分割表 | `fig1d.py`（data/record_cv/）、`fig5.py`（data/fig5_record_cv/） |
| `data_description/` データの性質（第 1 段） | `properties.py`、`v_ca_covariation.py` |
| `v_metric/` V の指標の根拠 | `checks.py`、`checks_fixed_n.py` |
| `coupled_fig1d/` 結合モデル Fig1D | `search.py` → `evaluation.py` → `judgment.py`、`null_comparison.py`、`null_noise_comparison.py`、`waveforms.py` |
| `coupled_fig5/` 結合モデル Fig5AB | `data.py`（入力）、`search.py` → `evaluation.py` → `judgment.py`、`waveforms.py` |
| `readout_stage3/` 段階 3（Ca の読み出し元） | `state.py` → `judgment.py`、`prediction_timing.py` |
| `search_checks/` 探し方・代表解の確認 | `optimization_budget.py`、`representative_rule_sensitivity.py` → `representative_rule_comparison.py`、`coverage.py`・`reference.py` → `sufficiency_summary.py`、`reference.py` → `reference_fold_comparison.py`（案 B main の 16 fold）、`coverage_waveforms.py`・`residual_waveforms.py`（fold ごとの残差の図） |
| `thesis_figures/` 修論の図 | `model_structure_en.py`、`model_architecture_ml.py`、`v_waveforms_en.py`（ほかに `figures/v_method/`） |

ルートに残すのは道具の `code_map_tables.py` だけ。

ほかに `configs/`（設定。一部は前段の結果フォルダを指す）、`data/`（下記）、`tests/`、`logs/`（終わった実行の log）、`docs/`、`legacy/`（下記）。

## 実行

環境は conda の `RC`（Python 3.9、numpy 1.26.4、scipy 1.13.1、pandas 2.2.3、matplotlib 3.9.2、scikit-learn 1.5.2）。リポジトリの根から実行する。

```
python -m pytest                              # テスト（約 1 分）
```

- 結果は `awa_vca.check_folder.run_folder` で `results/YYYY-MM-DD/<検証の名前>/HHMMSS/`（実行開始時の JST）に書く。既にあるフォルダには書かない。日付フォルダと検証フォルダの `README.md` に、開始時刻・目的・状態が自動で残る。
- 2026-11-17 までの結果は移行前の形 `results/YYYY-MM-DD/HHMMSS_<実行内容>/` のまま。
- results/ は文書（md・json・txt）と 1 MB 未満の CSV だけを git で管理する（.gitignore）。

## データ

**保管する対象と、使う対象を分けている。**

- 保管：`data/source/` に、実測データを元の構成と内容のまま全部置く（678 ファイル、5.8 GB、git 管理外、書き込み禁止）。
  - 中身は旧リポジトリの `input/` と `data/raw/` を、そのまま複製したもの。
  - 全ファイルの path・サイズ・SHA-256・系統は [data/source_manifest.csv](data/source_manifest.csv) にある。作り直しと照合は `python data/build_source_manifest.py legacy/DATA_SHA256SUMS_before_move.txt` で行う（移行前の hash と 1 つでも食い違えば止まる）。
  - 原本は旧リポジトリにも残っている。
- 使用：Fig1D の解析が読むのは、[data/recordings.csv](data/recordings.csv) に載った Fig1D N2 の 64 記録だけ。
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

678 ファイルのデータ、64 記録の対応表、旧版の checkpoint からの予測・指標が、旧リポジトリと一致することを確かめた。B1 の照合の詳細（`tests/test_migration.py`、`run.py` の再学習）は `coupled-64start` の README にある。

## legacy/（保管用）

| パス | 中身 |
|---|---|
| `legacy/awa/`、`legacy/experiments/`、`legacy/tests/` | 旧版のコードを無変更で複製したもの（`awa/vca/plotting.py` だけ、複製の際に追加） |
| `legacy/old_output/` | 旧リポジトリの `output/reservoir_ca_b1/`。checkpoint、予測、指標。照合に使う |
| `legacy/rerun_stopped_20261109/` | 複製直後に旧パイプラインを再実行した出力。選択後の段階の手前で止めた |
| `legacy/tools/compare_outputs.py` | 出力フォルダの数値の照合スクリプト |
| `legacy/DATA_SHA256SUMS_before_move.txt` | データを `data/source/` へ移す前の hash |

旧版の計画・報告（Report A・B、探索の Report）、レビューの記録、旧 docs は、旧リポジトリの `results/reservoir_ca_b1/` と `docs/` にある。
