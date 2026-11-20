# 4. 本文用の図表計画

- 方針：図は「どの問いに答えるか」で選んだ。既存の図を優先する。
- 作成状況の区分
  - 「既存」：図はある。体裁の点検は未。
  - 「既存（要改題）」：図はあるが、修論用にラベル・凡例の直しが要る。
  - 「要作成（集計のみ）」：保存済みの CSV から作図するだけで、新しい推定は要らない。
  - 「今回作成」：この整理で作った概念図。
- 代表波形について
  - 既存の予測の図は、どれも全設定（T100 の 15 設定と B1）を細線で重ねている。最良の設定は選んでいない。
  - 本文でもこの描き方を使い、代表の 1 設定は選ばない。
  - 1 設定だけを示す必要が出たら、性能を見ずに決める規則を事前に決めてから描く。たとえば「探索 1・fresh seed 20261114」（短い確認で使った設定）とする。この規則は**未決**（判断待ち）である。
- 灰帯の意味：個体の平均の ±SEM（個体の間のばらつき）と、細線の幅（設定の間のばらつき）を、凡例で区別して書く。

| 図表番号案 | 伝える主張 | パネル構成 | 元データ・生成元 | キャプション案 | 本文／付録 | 作成状況 |
|---|---|---|---|---|---|---|
| 図 1 | 研究の問いと検証の流れ。当初の問いと、追加した検証の区別 | 1 枚の流れ図 | `figures/research_flow.dot`（この整理） | 中心の問いから、基本性能・構造・Ca 経路・頑健性・別パネルへと検証を積み上げた流れ。青は 2026-11-09 の計画、橙は結果を受けて追加、灰の破線は未実施 | 本文 1 章 | 今回作成（概念図） |
| 図 2 | 学習・選択・較正・評価に使ったデータの区別 | 1 枚の流れ図 | `figures/data_flow.dot`（この整理） | 外側の fold（held 濃度 c）ごとの、Fig1D と Fig5AB の役割。Fig5 は較正（train3）と評価（held）にだけ使う | 本文 2 章 | 今回作成（概念図） |
| 図 3 | モデル構造：固定する段と学習する段、Ca 経路の差し替え | 刺激 → RS → RV → V̂ → Ca の段（4 経路）→ K | README の数式、`docs/b1_parameters_weights.md` 1 節 | 提案モデル（gated）と対照の Ca 経路。灰は固定、色は学習する係数 | 本文 3 章 | 要作成（概念図。数式から） |
| 表 1 | データの件数と使い方 | 図・濃度 × 記録数 × 役割 | `data/recordings.csv`、`data/fig5_recordings.csv`、`233956_fig5_n2_audit` | Fig1D と Fig5AB の N2 の記録数と、学習・評価での役割 | 本文 2 章 | 要作成（集計のみ） |
| 表 2 | 比較の対照の区別 | 参照・パネル差の対照・観測尺度の対照の定義と、使う情報 | `docs/fig5_gain_plan.md` 7 節、`ca_structure_compare.references` | モデルと同じ情報で作る参照と、モデルには見えない対照の区別 | 本文 2 章 | 要作成（表） |
| 図 4 | Fig1D の V・Ca の平均波形と、B1 の予測 | V・Ca × 5 濃度。個体（灰）、平均（黒）、pilot、search_selected | `2026-11-09/181310_b1_inspection/figures/voltage_all.png`、`calcium_all.png` | B1 は V の形と Ca の振幅の濃度依存の向きを再現するが、Ca の鋭い初期の山・2 段の減衰・基線の傾きは再現しない | 本文 4 章 | 既存（要改題。test 10⁻⁷ を含む点を明記） |
| 図 5 | B1 の内部の段 | V̂ → φ → J → C → F̂Ca | `181310_b1_inspection/figures/internal_stages.png` | ゲートは指数関数の裾で使われ、流入は小さい | 本文 4 章または付録 | 既存 |
| 図 6 | 10⁻⁶ の鋭い山 | 個体の 8〜16 s の V、固定状態での当てはめ A・B | `220438_peak_description/figures/individuals_8_16s.png`、`221744_peak_representation/figures/b1_fits.png` | 10⁻⁶ では個体の山の時刻が集中している。読み出しを 10⁻⁶ だけに当てると表せるが、全濃度で共有すると未達（in-sample） | 本文 4 章（小）または付録 | 既存 |
| 図 7 | 構造比較（V の S1） | 候補 × 探索の fresh の S1、対の差 | `213015_structure_compare/figures/structure_compare.png`、`fresh_summary.csv`、`differences.csv` | T100 − S200 は 3 探索で負。探索・seed のばらつきは差と同程度 | 本文 5 章 | 既存（要改題） |
| 図 8 | 構造 × 共通の Ca 変換での held の Ca | 濃度 × 候補の MSE（3 探索 × 5 seed の点）と参照の線 | `225309_ca_structure_compare/fold_metrics.csv`（既存の図は探索ごとの波形） | V の差は Ca に引き継がれず、10⁻⁶ は全設定が内挿の参照より大きい | 本文 5 章 | 要作成（集計のみ）。波形の図は付録 D（既存） |
| 図 9 | 4 経路の held の Ca 予測の波形 | 濃度（行）× 経路（列）。全 seed を細線 | `030740_ca_pathway_compare/figures/held_ca_search{1,2,3}.png`、`held_ca_b1.png` | 低濃度では gated、高濃度では direct が実測に近い。どの経路も 10⁻⁶ の初期の山を下回る | 本文 6 章（探索 1 を本文、2・3 と B1 を付録。探索 1 を本文にするのは番号順で、性能による選択ではない） | 既存 |
| 表 4 | 4 経路の held の Ca の MSE と参照 | 濃度 × 経路（探索ごとの seed 平均と範囲、B1）、参照の行 | `030740_ca_pathway_compare/REPORT.md` 2・4 節、`summary_held_mse.csv` | 濃度別の held の Ca の MSE。参照より小さかった設定の数を併記 | 本文 6 章 | 要作成（集計のみ） |
| 図 10 | 経路の差の向き | 濃度ごとの direct − gated、linear − gated、exp − gated の分布（15 設定の点） | `030740_ca_pathway_compare/differences.csv` | direct − gated は低濃度で正、高濃度で負。件数を併記する | 本文 6 章 | 要作成（集計のみ） |
| 図 11 | ゲートの使用範囲と別解 | z の範囲（train・held）、σ の下限の解と内部の解の held の MSE | `030740_ca_pathway_compare/summary_gate_range*.csv`、`summary_sigma_near_ties.csv` | σ が内部の解は z ≤ −3.37 の裾で使われる。10⁻⁶ では、loss の差 1 % 以内の別解で held の MSE が大きく変わる | 本文 6 章（小）＋付録 | 要作成（集計のみ） |
| 図 12 | 学習の重みの頑健性 | 濃度 × 経路の Δ（濃度等重み − 個体等重み）。解の種類が同じ推定と、切り替わった推定を分ける | `162034_ca_weight_compare/check_solution_transitions.csv`、`check_transition_summary.csv` | 連続的な変化が 3 探索で一致したのは 10⁻⁵ だけ。10⁻⁶ の大きな変化は解の切り替わり | 本文 6 章 | 要作成（集計のみ）。既存の波形の図は付録 |
| 図 13 | Fig1D と Fig5AB の観測の違い | V・Ca × 4 濃度の平均 ± SEM（同じ縦軸） | `000243_fig5_n2_describe/figures/mean_sem_{voltage,calcium}.png` | Fig5 は振幅が小さく、Ca の刺激後の成分が相対的に大きい。濃度ごとのピーク正規化はしていない | 本文 7 章 | 既存 |
| 図 14 | 無調整の予測と Fig5 | 経路 × 濃度。Fig5 の平均 ± SEM、予測 15 設定 | `000301_fig5_n2_transfer/figures/calcium_*_{gated,direct}.png`、`voltage_rebuilt.png` | 高濃度の時間の形は合い、振幅は大きく出る | 本文 7 章 | 既存（重み 2 条件のうち、本文には個体等重みを、付録に濃度等重みを置く案） |
| 図 15 | 観測ゲインの較正の前後 | (a) 波形（無調整・較正後）、(b) held の MSE の比の分布、(c) 局面ごとの MSE | `012952_fig5_gain_calibration/figures/*.png`、`held_metrics.csv`、`summary_held.csv` | 較正で V（10⁻⁸〜10⁻⁵）と Ca 10⁻⁵ の誤差は減るが、Ca の post は増える | 本文 7 章 | (a) 既存、(b)(c) 要作成（集計のみ） |
| 表 5 | 較正の前後の held の誤差と悪化件数 | 経路 × 重み × 濃度：無調整、較正後、比の中央値、悪化件数 | `012952_fig5_gain_calibration/REPORT.md` 5 節、13 節 | 較正後 / 無調整の比（設定中央値）と、較正で増えた設定の数 | 本文 7 章 | 要作成（表。数値は REPORT にある） |
| 図 16 | 経路差と参照：較正の前後 | direct − gated の分布（無調整・較正後）、参照・g_obs の別表 | `012952_fig5_gain_calibration/pathway_differences.csv`、`references_calibrated.csv`、`panel_scale_control.csv` | 経路差の向きは較正後も残る。参照の較正は生成条件が違うので、優位性の根拠にしない | 本文 7 章（差）＋付録（参照） | 要作成（集計のみ） |
| 表 6 | 主張と根拠 | `05_claims_evidence.md` の表 | この整理 | 主な主張、根拠、制約、強さ | 本文 8 章 | 今回作成（文章） |
| 付録表 A | 照合の一覧 | 解析 × 照合 × 件数 × 最大差 × 許容 | 各 REPORT の照合の節、`check_*.csv` | 比較に使ったすべての数値は、保存されたコード・データ・係数から再現された | 付録 A | 要作成（集計のみ） |
| 付録図 B | 最適化の局所診断 | 局所 GN 近似の改善、最小特異方向 | `2026-11-09/201112_ca_local_diagnostics`、`docs/optimization_spec_audit.md` | 数値的な詰め不足は、Ca の誤差の主因ではないと判断した | 付録 B | 既存の CSV から作成（集計のみ） |
| 付録図 C | 構造比較の再現波形 | 探索ごとの主・補助候補の held の V | `215952_structure_waveforms/figures/*.png` | 構造の差は主に 10⁻⁸ の刺激後半から来る | 付録 D | 既存 |

## 作図で守ること
- 新しいモデルの実行・最適化・推測統計はしない。保存済みの CSV・npz だけを読む。
- 作図のスクリプトは、別の結果フォルダ（`results/YYYY-MM-DD/HHMMSS_thesis_figures/`）で作る。既存の図は上書きしない。
- 「中央値の差」「対応する差の中央値」「比の中央値」を、軸名・キャプションで区別する。図 10・図 16 は、対応する差（同じ設定の direct − gated）の分布を示す。
- 未定義の値（低応答・not_confirmed_by_9s・zero_gain など）は描かずに、件数を注記する。
