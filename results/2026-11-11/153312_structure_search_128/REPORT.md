# 全探索の集約：structure_search_128：128 ノード基準の構造・探索範囲・最適化方法の探索（内側の得点だけ）

- この REPORT は 計画の既定の全探索（現行・広域）の集約。
- 条件：N2・Fig1D・train 4 濃度・密度 0.2・スペクトル半径 0.9・128 ノード基準・入れ子の濃度 LOCO
- 計画：docs/structure_search_128_revision_plan.md。目的：128 ノード基準の構造・探索の探索（系列 ['current', 'wide']、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 128）
- β の格子：35 点（1e-12〜1e+05）、sha256 3ac9abbb2da8cf046a467bb88e383f4022ee583f428a2abe667dbe6abde74567、設定ファイル configs/beta_grid_search_35.json（写しは beta_grid.json）。全構造・両系列で共通。観測や得点を理由に格子を変えていない。
- この結果は、内側の得点 J(h)（外側 fold の train3 だけから作る）だけを含む。**外側 held の得点は計算も保存もしていない**。J は選択に使った得点であり、選択後の性能ではない。構造の優劣・採用は、外側の評価（structure_search_128_outer.py、本実行の後）まで判断しない。
- 内側の各 fold は 2 濃度で学習し、端の濃度を外す内側 fold は外挿になる。外側（3 濃度で学習）とは問題が違い、選ぶ h がその違いに影響されうる（限界）。
- J(h, β) = 内側 3 fold × 選択用 seed 5 個の MSE の平均、J(h) = min_β。同点：β：J(h, β) 最小、同値なら大きい β。h：J(h) 最小、同値なら試行番号の小さい方
- TPE：optuna 4.3.0、論理評価番号 n の提案の直前に、seed = 基本 seed + n の新しい TPESampler を作って study.sampler に設定する（基本 seed は tpe_seeds.csv）。設定は plan.json（読み戻した実際の値）。
- 環境：複製環境 awa_vca_tpe。pip check は tensorflow 2.13.1 と typing_extensions 4.16.0 の非互換を報告する。この解析は tensorflow を使わない。環境全体に問題が無いとは確認していない（environment.json）。

## 評価の数
```
 series method structure  n_evaluations
current  sobol      S128           6144
current  sobol      S256           6144
current  sobol      T128           6144
current  sobol T128-both           6144
current  sobol T128-tied           6144
current    tpe      S128           4608
current    tpe      S256           4608
current    tpe      T128           4608
current    tpe T128-both           4608
current    tpe T128-tied           4608
   wide  sobol      S128           6144
   wide  sobol      S256           6144
   wide  sobol      T128           6144
   wide  sobol T128-both           6144
   wide  sobol T128-tied           6144
   wide    tpe      S128           4608
   wide    tpe      S256           4608
   wide    tpe      T128           4608
   wide    tpe T128-both           4608
   wide    tpe T128-tied           4608
```

## 記録・ユニークな h・状態の生成の数（manifest.json。計画どおりの全探索の予定）
- Sobol は 1 点の状態を 4 fold で共有する（記録は fold ごとに 1 件、ユニークな h と状態の生成は 1 回）。TPE は fold ごとに別の点（記録・h・状態の生成が 1 つずつ）。最初の n_init 点は TPE の共有の初期点で、記録は Sobol の stream にあり TPE の記録には数えない。512 は 256 の続き（同じ stream・同じ study）。
```
         構成      系列    評価の位置  記録の予定  ユニークなh  状態の生成  状態の実行回数
current_256 current   1..256  23040   11520  11520   192000
current_512 current 257..512  30720   19200  19200   307200
   wide_256    wide   1..256  23040   11520  11520   192000
   wide_512    wide 257..512  30720   19200  19200   307200
```
- 全探索の記録の合計の予定：107,520。この実行の記録：107,520。

## 試行の状態（stream ごとの表は stream_states.csv。COMPLETE・FAIL・中断の再試行を区別する）
- COMPLETE：評価が済み、記録がある試行（予算・選択の数え方の基準）。FAIL：中断で孤立した試行を再開のときに FAIL にしたもの（記録なし、同じ論理評価番号で再試行）。中断の再試行：events.jsonl の、記録の無いまま残って FAIL にした試行の数（orphan_retries）。completed_from_record：記録の後・tell の前に止まり、記録の J で COMPLETE に戻した試行の数。Sobol の stream は journal が無いので該当なし（NaN）。
```
 series method structure  n_records  journal_complete  journal_fail  journal_running  orphan_retries  completed_from_record
current  sobol      S128       6144               NaN           NaN              NaN             NaN                    NaN
current  sobol      S256       6144               NaN           NaN              NaN             NaN                    NaN
current  sobol      T128       6144               NaN           NaN              NaN             NaN                    NaN
current  sobol T128-both       6144               NaN           NaN              NaN             NaN                    NaN
current  sobol T128-tied       6144               NaN           NaN              NaN             NaN                    NaN
current    tpe      S128       4608            6144.0           0.0              0.0             0.0                    0.0
current    tpe      S256       4608            6144.0           0.0              0.0             0.0                    0.0
current    tpe      T128       4608            6144.0           0.0              0.0             0.0                    0.0
current    tpe T128-both       4608            6144.0           0.0              0.0             0.0                    0.0
current    tpe T128-tied       4608            6144.0           0.0              0.0             0.0                    0.0
   wide  sobol      S128       6144               NaN           NaN              NaN             NaN                    NaN
   wide  sobol      S256       6144               NaN           NaN              NaN             NaN                    NaN
   wide  sobol      T128       6144               NaN           NaN              NaN             NaN                    NaN
   wide  sobol T128-both       6144               NaN           NaN              NaN             NaN                    NaN
   wide  sobol T128-tied       6144               NaN           NaN              NaN             NaN                    NaN
   wide    tpe      S128       4608            6144.0           0.0              0.0             0.0                    0.0
   wide    tpe      S256       4608            6144.0           0.0              0.0             0.0                    0.0
   wide    tpe      T128       4608            6144.0           0.0              0.0             0.0                    0.0
   wide    tpe T128-both       4608            6144.0           0.0              0.0             0.0                    0.0
   wide    tpe T128-tied       4608            6144.0           0.0              0.0             0.0                    0.0
```

## 予算に達した時点の選択の J（stream をまたいだ中央値・最小・最大。選択は selections.csv）
```
 series method structure  budget   median      min      max  count
current  sobol      S128     256 0.055108 0.039204 0.061658     15
current  sobol      S128     512 0.055113 0.039167  0.06156     14
current  sobol      S256     256 0.051948 0.038758 0.061399     16
current  sobol      S256     512 0.051915 0.038758 0.061356     14
current  sobol      T128     256 0.050115 0.036068 0.058408     14
current  sobol      T128     512 0.048441 0.036068 0.057878     13
current  sobol T128-both     256 0.048595 0.036415 0.061732     14
current  sobol T128-both     512 0.046818 0.036415 0.060774     14
current  sobol T128-tied     256 0.052346 0.037705 0.060829     14
current  sobol T128-tied     512 0.052311 0.037624 0.060829     14
current    tpe      S128     256 0.046253 0.039079 0.061471      9
current    tpe      S128     512 0.046156 0.039078 0.061461     10
current    tpe      S256     256 0.046008 0.038728 0.061246      8
current    tpe      S256     512 0.045996 0.038728 0.061123     10
current    tpe      T128     256 0.045298 0.035205 0.056658     10
current    tpe      T128     512 0.045259 0.034781 0.056515     11
current    tpe T128-both     256 0.045798 0.037061 0.059121     10
current    tpe T128-both     512 0.045612 0.037061 0.058492     10
current    tpe T128-tied     256 0.045301 0.037379  0.05996     10
current    tpe T128-tied     512 0.045261 0.037343 0.059782     10
   wide  sobol      S128     256 0.054986 0.039307 0.056929     15
   wide  sobol      S128     512 0.054986 0.039128 0.056489     15
   wide  sobol      S256     256  0.05288 0.038781 0.056818     17
   wide  sobol      S256     512 0.052899 0.038781  0.05648     16
   wide  sobol      T128     256 0.046077 0.036784 0.055849     15
   wide  sobol      T128     512 0.045489 0.036784 0.055849     14
   wide  sobol T128-both     256 0.046383  0.03707 0.056413     14
   wide  sobol T128-both     512 0.045859  0.03707 0.056413     13
   wide  sobol T128-tied     256 0.046203 0.038964 0.055855     16
   wide  sobol T128-tied     512 0.046437 0.038453 0.055855     14
   wide    tpe      S128     256 0.046207 0.039153 0.056335      9
   wide    tpe      S128     512 0.046161 0.039078 0.056329      9
   wide    tpe      S256     256 0.046004 0.038768 0.056332      7
   wide    tpe      S256     512 0.045985 0.038735 0.056332      8
   wide    tpe      T128     256 0.046075 0.037517 0.055785      9
   wide    tpe      T128     512  0.04497  0.03743 0.055757     10
   wide    tpe T128-both     256 0.045852 0.037386  0.05595     10
   wide    tpe T128-both     512 0.045606 0.037152  0.05547     11
   wide    tpe T128-tied     256 0.045396 0.037507 0.055791      8
   wide    tpe T128-tied     512  0.04527 0.037346 0.055788     10
```

## 保存の形式と容量
- streams/<系列>_<構造>_rep<反復>_<方法>_fold<fold>/evaluations.jsonl：1 評価 1 行。格子の点ごとの J(h, β)（j_beta）、内側 fold × seed × β の MSE（mse、(選択用 seed, 内側 fold 3, 格子の点数)）、tr(G)・観測 SD・予測 SD・診断 (a)(b)、時間の列。
- selections.jsonl：予算に達した時点の選択（h*・β*・J）。journal.log：TPE の study。stream.json：登録の記録。
- 集約の表（このスクリプト）：evaluations.csv（要約の列）、selections.csv、diagnostics_budget.csv、diagnostics_near_tied.csv。
```
             file  n_files  megabytes
evaluations.jsonl      240    1463.21
 selections.jsonl      240       0.54
      journal.log      120      68.18
      stream.json      120       0.44
```
- evaluations.jsonl は 1 評価あたり約 13609 バイト。計画の全評価（107,520 行）の見積もりは約 1463 MB（JSONL を実測の比で外挿。CSV の要約・journal は別に数十 MB 以下の見込み）。

## 1 評価あたりの時間の平均 [s]（sec_state は状態の生成、sec_solve は読み出しの求解、sec_propose は TPE の提案、sec_register は TPE の登録）
```
method structure  sec_state  sec_solve  sec_propose  sec_register
 sobol      S128      0.233      0.435          NaN           NaN
 sobol      S256      0.671      1.106          NaN           NaN
 sobol      T128      0.521      0.449          NaN           NaN
 sobol T128-both      0.516      1.114          NaN           NaN
 sobol T128-tied      0.512      0.443          NaN           NaN
   tpe      S128      0.195      0.441        0.024         0.001
   tpe      S256      0.599      1.107        0.024         0.001
   tpe      T128      0.423      0.447        0.043         0.001
   tpe T128-both      0.430      1.114        0.043         0.001
   tpe T128-tied      0.420      0.446        0.033         0.001
```

## 診断（保存だけ。予算・範囲・選択を変えない）
- 評価ごとの診断（evaluations.csv）：trace_ratio（β·d/tr G）、sd_ratio（低分散の比、0.01 未満を印）、n_low_variance（内側 15 個のうち印の数）。印の付いた評価：435 / 107520。未定義の理由が付いた評価：0。
- 延長の目安・境界の指標：diagnostics_budget.csv（480 行）。ほぼ tied の点：diagnostics_near_tied.csv（96 行）。
- 状態の大きさ（xS・xV の SD）は、選んだ h* での評価用 seed ごとの診断で、外側の評価のスクリプトで計算する。

## 未了
- 外側 held の評価・Ca の副評価・非入れ子の S1：structure_search_128_outer.py（探索をすべて確定した後。今回の承認の範囲外）。
