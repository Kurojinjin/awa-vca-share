# 仕様書：4 濃度 LOCO での V の探索（実行中の本探索）

作成：2026-11-12 17:10 JST。対象の実行：`results/2026-11-12/155550_v_search`（15:55:50 開始）。
この文書は、実行中の探索の条件・使用版・出力・完了後の手順を 1 か所にまとめた要約である。条件の正本は `docs/v_search_plan.md`（第 4 版）と結果フォルダの `plan.json` で、食い違いがあればそちらを優先する。
`docs/v_search_plan.md` は再開時の hash 照合の対象なので、この仕様書は別のファイルにした（計画は変更していない）。

## 1. 目的と位置付け

- V の予測モデル（リザバー＋線形のリッジ読み出し）の超パラメータ h と正則化 β を、5 構造・2 探索範囲について選ぶ。
- 選択の基準は、4 濃度（10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵）の濃度 LOCO（3 濃度で学習、1 濃度で検証 × 4）の N0 の平均 J_N。入れ子の外側は無い。
- J_N は選択に使う得点で、選択から独立した性能の推定ではない。4 濃度は過去の評価・指標の設計で既に見ている。
- 10⁻⁷ は読み込まない（`plan.json` の ten_minus_seven = 読み込まない）。

## 2. データ

| 項目 | 内容 |
|---|---|
| 学習・選択に使う記録 | `data/recordings.csv` に載った 4 濃度の 48 記録（`v_search.load_train` が 4 濃度・48 記録を検査） |
| 元データの照合 | `check_source_hashes`（`data/source_manifest.csv`）。結果フォルダに `data_sha256.csv` |
| 使わないもの | 10⁻⁷、Fig1E、Fig2、Fig5、Ca |

## 3. 得点（凍結した主指標 N0）

主指標の凍結：`results/2026-11-12/041642_v_metric_freeze/primary_metric.json`（sha256 `bc7e536d2f9573d882a2df8a28348ce25e6cabe969f5d26b34267be5a54ad83b`）。

1. 候補 h と行列 seed s ごとに、4 濃度の状態を作る（h と seed だけで決まり、観測は含まない）。
2. 検証の濃度 c ごとに、残る 3 濃度の各記録の v′ = v − mean(v[0:200]) で読み出しを解く。SVD を 1 回行い、β 格子の 35 点で使い回す。学習では記録数の重みを使う（`train.design_matrix`、`train.ridge_svd`）。
3. 検証の目標 y′_c は、濃度 c の個体平均から刺激前の平均を引いたもの。評価窓は W = フレーム 200〜599（20 Hz、10〜30 s）。
4. 誤差と NRMSE：
   - E_csβ = mean_W(ŷ − y′)²
   - NRMSE_csβ = √E_csβ / d_c
   - d_c = max(√mean_W y′_c², a_floor)、a_floor = 0.1025553013399771（凍結値。開始・再開のときに 48 記録から計算し直し、== で照合する）
5. 集約と選択：
   - J_N(h, β) = 4 濃度 × 10 seed の NRMSE の算術平均（集約 A）。
   - β*(h) = argmin_β J_N(h, β)。同値なら大きい β。
   - J_N(h) = J_N(h, β*)。
6. 記録はするが選択には使わないもの：
   - M0（E の平均、β ごと）
   - β* での濃度別の N0・M0
   - 刺激中（200〜399）と刺激後（400〜599）の E
   - 状態・解・提案にかかった時間

平滑化はしない。β 格子は `configs/beta_grid_search_35.json`（1e−12〜1e5、35 点、sha256 `3ac9abbb2da8cf046a467bb88e383f4022ee583f428a2abe667dbe6abde74567`）。

## 4. モデルと探索空間

共通：密度 0.2、スペクトル半径 0.9。構造の定義は `awa_vca/nested_selection.STRUCTURES`。

| 構造 | 種類・ノード数 | パラメータ |
|---|---|---|
| S128 | single, 128 | alpha, input_scale |
| S256 | single, 256 | alpha, input_scale |
| T128-tied | tied, 128 | alpha, input_scale, inter_scale |
| T128 | two, 128 | alpha_s, alpha_v, input_scale, inter_scale |
| T128-both | both, 128 | alpha_s, alpha_v, input_scale, inter_scale |

探索範囲はどれも対数で一様にとる。

| 範囲 | alpha 系 | input_scale | inter_scale |
|---|---|---|---|
| current | 0.01〜1 | 0.01〜1 | 0.03〜1 |
| wide | 0.001〜1 | 0.001〜10 | 0.001〜10 |

## 5. 探索の方法

- **stream**：（範囲、構造、反復、方法）の組で、2 × 5 × 3 × 2 = 60 本。
- **Sobol**：1 本あたり 1,024 点。
  - scramble seed は、current では反復番号、wide では 100 ＋ 反復番号。
- **Sobol＋TPE**：同じ（範囲・構造・反復）の Sobol の最初の 128 点を完了した試行として登録し、論理評価番号 129〜1,024 の 896 点を TPE で提案する。
  - TPE の設定：多変量、n_ei_candidates 48、γ = min(⌈0.2n⌉, 50)、optuna 4.3.0。
  - 基本 seed ＝ 200,000,000 ＋ ((範囲番号 × 5 ＋ 構造番号) × 10 ＋ 反復) × 10,000。一覧は `tpe_seeds.csv`。
  - 論理評価番号 n の提案では、seed ＝ 基本 seed ＋ n の新しい sampler を作る。止めて再開しても同じ提案になる。
- **snapshot**：論理評価番号 256・512・1,024 の時点の選択（h*・β*・J_N）を `selections.jsonl` に一度だけ書く。
- **同値の規則**：J_N(h) が同じなら、論理評価番号の小さい方を選ぶ。
- **代表候補**：範囲・構造ごとに、両方法・3 反復の全履歴で J_N(h) が最小の点。共有の 128 点は 1 回だけ数える。
  - 同値なら、反復の番号 → Sobol を先 → 論理評価番号 の順で小さい方。

## 6. 行列 seed の 3 集合

| 役割 | seed | この実行での使用 |
|---|---|---|
| 選択（目的関数） | 20261109〜13、20261119〜23（10 個） | 使う（全試行で固定） |
| 上位候補の seed 依存の診断 | 20261124〜33（10 個） | 使わない（完了後、別に承認を受けて `v_search_rescore.py` で使う） |
| 後の 10⁻⁷ の評価 | 20261114〜18（5 個） | 使わない |

## 7. 予定の件数

| 項目 | 件数 |
|---|---:|
| stream | 60（Sobol 30、TPE 30） |
| 論理評価 | 61,440（60 × 1,024） |
| 保存される評価の記録 | 57,600（Sobol 30 × 1,024 ＋ TPE 30 × 896。共有の 128 点は Sobol 側に 1 回だけ） |
| snapshot | 180（60 × 3） |
| 1 候補の読み出しの組 | 40（4 fold × 10 seed） |

## 8. 使用版と実行環境

| 項目 | 値 |
|---|---|
| 凍結 | `results/2026-11-12/045914_v_search_freeze`、manifest.csv sha256 `ffde0f9b1e5e83e8263c6e49ad6dd8af80ea8b6896c31c91746d28458a31ce04`（26 ファイル、開始前に再照合して変更 0 件） |
| テスト | 全 273 件合格（`logs/2026-11-12/pytest_before_v_search.log`） |
| Python 環境 | `/data/opt/conda_envs/awa_vca_tpe`。Python 3.9.20、numpy 1.26.4、scipy 1.13.1、pandas 2.2.3、optuna 4.3.0 |
| スレッド | OMP・OPENBLAS・MKL とも 1 |
| 再開時の照合 | `code_sha256.csv` の 16 ファイル（探索・集約・再採点のコード、依存する `awa_vca/`、`docs/v_search_plan.md`、primary_metric.json、`data/recordings.csv`）。違えばジョブは何も書かずに止まる |
| 各記録の照合値 | β 格子の sha256、主指標の sha256 |

## 9. 実行の管理

- **起動**：`nohup bash run_v_search.sh v_search 10 > v_search_run.log 2>&1 &`（15:55:50）。並列 10。
- **プロセスグループ**：3188362（`run.pgid`）。開始時に、実際のプロセスと一致することを確かめた。
- **流れ**：
  1. フェーズ 1 で Sobol 30 本を流す。重い構造を先に流す。
  2. フェーズ 2 で TPE 30 本を流す。Sobol に失敗があれば始めない。
  3. `v_search_collect.py --status 完了|失敗` で集約し、README に状態を書く。
- **排他**：stream ごとの flock。2 つ目のプロセスは何も書かずに止まる。
- **記録**：1 評価 1 行を追記して fsync する。順序は 提案 → 評価 → 記録 → tell。
- **監視**：
  ```
  F=results/2026-11-12/155550_v_search
  tail -f v_search_run.log
  wc -l $F/streams/*/evaluations.jsonl | tail -1     # 完了時 57,600
  ps -o pid,pgid,etime,cmd -g $(cat $F/run.pgid)
  ```
- **停止**：`kill -TERM -- -$(cat $F/run.pgid)`。この run のプロセスグループだけが止まる。
- **再開**：`RESUME_FOLDER=$F nohup bash run_v_search.sh v_search 10 >> v_search_run.log 2>&1 &`。済んだ評価は飛ばす。

### 進み具合（2026-11-12 17:09 時点、記録の行数だけ。得点は見ていない）

- フェーズ 1（Sobol）の途中。stream のフォルダは 14 本で、記録は 11,204 行。
- 1,024 点に達した stream：current の T128 の反復 1〜3、T128-tied の反復 1。
- 見込みは約 6 時間（見積もり）。

## 10. 出力（結果フォルダの直下）

| ファイル | 内容 |
|---|---|
| `plan.json`, `beta_grid.json`, `primary_metric.json`, `code_sha256.csv`, `data_sha256.csv`, `environment.json`, `tpe_seeds.csv`, `invocations.jsonl` | 条件・使用版・環境 |
| `streams/<範囲>_<構造>_rep<反復>_<方法>/evaluations.jsonl` | 評価の記録 |
| `streams/<範囲>_<構造>_rep<反復>_<方法>/selections.jsonl` | snapshot |
| TPE の journal | stream のフォルダ内 |
| `logs/*.log`, `jobs_*.txt` | ジョブごとのログとコマンド |
| `evaluations.csv` | 集約（完了時）：評価の一覧 |
| `snapshots.csv` | 集約：snapshot |
| `rep_best.csv` | 集約：反復ごとの最良点 |
| `representatives.csv` | 集約：代表候補 |
| `improvement.csv` | 集約：snapshot の間の改善 |
| `references.csv` | 集約：対照の得点 |
| `REPORT.md` | 集約の報告 |

`references.csv` には次の 3 つの対照を、同じ J_N の定義で出す。

| 対照 | 位置付け |
|---|---|
| 予測 0 | 無応答の基準予測 |
| train3 の平均波形 | 濃度によらない波形予測の基準 |
| 各 stream の Sobol の点の J_N の中央値 | 探索分布での典型的な得点の参照。帰無モデルではない |

## 11. 完了後に行うこと（利用者の指示 2026-11-12）

1. **既定の集約**：`run_v_search.sh` の最後で自動的に実行される。その実行と状態を確かめる。
2. **完全性の確認**：読むだけの検査を行い、結果は新しい結果フォルダに保存する。
   - 件数：stream 60、保存された評価の記録 57,600、snapshot 180。保存された記録と論理評価 61,440 は分けて数える。
   - 論理評価番号が連続していること。
   - 全記録の β 格子の hash と主指標の sha256 が plan と一致すること。
   - コード・manifest が凍結 045914 と一致すること。
   - ログ・終了状態に失敗や FAIL が無いこと。
   - README の状態。
   - 出力の hash。
3. **保存と報告**：結果、使用版、実行状況（実時間、失敗）、代表候補、濃度別の結果（N0・M0・刺激中と刺激後の誤差・対照）を保存して報告する。**報告の後は止める。**

読み方は計画の 8.3 節で事前に固定している。
- 主の記述は、代表候補の J_N、濃度別の N0、S128 との差。
- 探索による変動は、rep_best の 3 値とその範囲を数値で書く。
- 「ばらつきの範囲内」という自動の判定はしない。

## 12. まだ行わないこと

- 上位候補の別 seed での再採点（`v_search_rescore.py`）
- 10⁻⁷ の読み込みと評価
- 候補の再選択
- 基本モデルの採用
- 得点を見た後の条件の変更：予算の延長・打ち切り、構造・範囲・方法の除外
- 主指標の変更
- Ca・ゲート・Ca 帰還
- Fig5・Fig2 の利用
