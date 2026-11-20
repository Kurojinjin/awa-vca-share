# 修論全体の構成整理（2026-11-11）

既存の計画・コード・保存結果・REPORT・handoff を読み、修論の構成案としてまとめた。

- 新しい解析・学習・推定・作図用の集計はしていない。既存の結果・計画書・図も変えていない。
- ここにあるのは**構成案**であり、確定した研究結果ではない。研究結果は、引用した各結果フォルダの REPORT（レビュー後の版）にある。

## ファイル

| ファイル | 内容（依頼の項目） |
|---|---|
| `01_story_and_summary.md` | 研究全体の要約（5-1） |
| `02_plan_and_categories.md` | 計画の経緯、当初計画と成果の対応表（5-2）、カテゴリ別の各検証の対応（3） |
| `03_chapter_structure.md` | 推奨する章構成（5-3） |
| `04_figure_table_plan.md` | 本文用の図表計画（5-5） |
| `05_claims_evidence.md` | 主な主張と根拠の対応（5-6）。critic 1 回の指摘と扱いを含む |
| `06_draft_text.md` | 本文のたたき台（5-7） |
| `07_remaining_work.md` | 残作業の 3 区分（5-8） |
| `figures/research_flow.{dot,svg,png}` | 図案 1：研究上の問いと検証の流れ（概念図） |
| `figures/data_flow.{dot,svg,png}` | 図案 2：データと評価の流れ（概念図） |
| `figures/render_figures.sh` | DOT から SVG・PNG を作る（Graphviz）。編集は .dot で行う |

- 2 枚の図は、どちらも概念図である。実測の結果は描いていない。
- 凡例で次を区別している。
  - 当初の計画に含まれる検証
  - 結果を受けて追加した検証
  - 未実施の検証
  - 未確認の接続

## 参照した主要資料

| 種類 | 資料（所在） |
|---|---|
| 規則・方針 | `.claude/CLAUDE.md`、`docs/research.md`（2026-11-09）、`docs/handoff.md`（全体）、`README.md` |
| 旧計画（旧リポジトリ `/data/Users/kuroki/JintoKuroki_MRC/docs/`） | `FINAL_MODEL_DESIGN.md`（2026-08-28）、`MODEL_ARCHITECTURE.md`、`SUMMER_2026_REPORT_notion.md`（2026-10-06）、`PHENOMENON_DEFINITIONS.md`（2026-10-19〜29）、`MODEL_STAGE_PLAN.md` v1（2026-10-20） |
| 計画書 | `docs/structure_comparison_design.md`、`docs/search_comparison_plan.md`、`docs/peak_representation_plan.md`、`docs/ca_structure_plan.md`、`docs/ca_pathway_plan.md`、`docs/ca_weight_plan.md`、`docs/fig5_transfer_plan.md`、`docs/fig5_gain_plan.md`、`docs/history/`、`docs/b1_parameters_weights.md`、`docs/optimization_spec_audit.md`（見出しのみ） |
| 結果（2026-11-09） | `175603_pilot`、`175614_search_selected`、`181310_b1_inspection`、`213015_structure_compare`、`215952_structure_waveforms`（図の一覧のみ）、`220438_peak_description`、`221744_peak_representation`、`225309_ca_structure_compare`、日付フォルダの README |
| 結果（2026-11-10） | `030740_ca_pathway_compare`（7・8 節と修正の記録を含む）、`162034_ca_weight_compare`（8・9 節）、`233956_fig5_n2_audit` |
| 結果（2026-11-11） | `000243_fig5_n2_describe`、`000301_fig5_n2_transfer`（11 節）、`012952_fig5_gain_calibration`（13・14 節のレビュー後の版）、`010257_fig5_gain_smoke`（訂正済み） |
| 図 | 各結果フォルダの `figures/` の一覧。中身を見たのは `030740/figures/held_ca_search1.png` と `012952/figures/calcium_concentration_gated.png` だけ |

## 未確認事項（判断が必要なもの）

1. **計画の転換の理由**
   - 2026-10-20 の段階モデル（K1 など）から、2026-11-09 の固定リザバー（B1）へ移った理由は、この repo の資料に無い。
   - 修論で経緯をどこまで書くかも未定である。
2. **当初の問いの範囲**
   - 2026-11-09 の問いは「濃度や刺激の履歴」を含む。主実験 2（履歴）は未実施である。
   - 修論の問いを濃度に限るか、履歴まで含めるか。
3. **旧計画の P1・P2・P3**：修論に含めるか。2026-11-09 の時点で「結び付けは未定」とされ、指標は未計算である。
4. **濃度 LOCO の指導教員との合意**：旧の決定 6 で「合意が必要」とされた。合意の記録はこの repo に無い。
5. **独自性の位置づけ**：先行研究との比較の整理は、この repo に無い。
6. **τK = 0.4 s の出典**：未確認（handoff 3.3）。
7. **EGL-19**
   - 旧リポジトリの結果（記述）を修論に使うか。
   - 新しい枠組みでの補助の検証は未実施である。
8. **代表波形の選び方**
   - 既存の図は全設定を重ねているので、選択は要らない。
   - 1 設定を示す必要がある場合の規則は、未決である。
9. **主張 19（10⁻⁶ の山）の強さ**：2026-11-09 に確定した「整合」のままにするか、critic の推奨する「可能性」にするか。
10. **探索方法の比較（BO 対 Sobol）**：本実行は保留のまま。修論に含めるか。

## 既存の結果で見つかった問題（再実行はしていない）

- `results/2026-11-10/030740_ca_pathway_compare/REPORT.md` 6 節の本文には、「gated：15 回中 10 回」が残っている。
  - 2026-11-10 の修正の記録で 9 回に訂正し、handoff にも書いた。しかし本文の数字は直していない。
  - 影響範囲：同じ節の数（gated の別解が並んだ推定の数）だけである。他の数値・CSV・結論には影響しない。
  - 修正は文面だけで済む。利用者の判断待ち。
- 符号タグ「3 探索・seed で同じ符号」は、定義（12/15 以上）が名前から読み取りにくい。
  - 030740・162034・000301・012952 の表で使っている。
  - 計算の誤りではない。修論では件数で書く（`05_claims_evidence.md` の前提）。

## critic

`05_claims_evidence.md` に 1 回通した（規則：修論の主張を固めるとき）。

- 確かめられる指摘は、保存済みの値で確かめた。
- 指摘 7（相関は帰無でも高い）は指摘どおりだった。000301 の references_fig5.csv で、参照の相関も 0.85〜0.96 だった。
- これを受けて、主張 10 と要約・本文のたたき台を弱めた。
- 扱いの一覧は `05_claims_evidence.md` の末尾にある。
