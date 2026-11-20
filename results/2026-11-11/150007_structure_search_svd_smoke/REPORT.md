# 短い確認（既定と違う予算・範囲）：structure_search_svd_smoke：128 ノード基準の構造・探索範囲・最適化方法の探索（内側の得点だけ）

- この REPORT は **短い確認、または既定と違う実行の集約**。既定との違い：n_init = 8（既定 128）；系列 current の選択の予算 [12, 16]（既定 [256, 512]）；系列 wide の選択の予算 [12, 16]（既定 [256, 512]）；stream の数 32（既定 240）。
- 条件：N2・Fig1D・train 4 濃度・密度 0.2・スペクトル半径 0.9・128 ノード基準・入れ子の濃度 LOCO
- 計画：docs/structure_search_128_revision_plan.md。目的：128 ノード基準の構造・探索の探索（系列 ['current', 'wide']、構造 ['T128', 'S256']、反復 [1]、fold [0, 1, 2, 3]、n_init 8）
- β の格子：35 点（1e-12〜1e+05）、sha256 3ac9abbb2da8cf046a467bb88e383f4022ee583f428a2abe667dbe6abde74567、設定ファイル /tmp/claude-1042/-data-Users-kuroki-awa-vca/6856603d-4361-411c-bb55-e7f386397344/scratchpad/beta_grid_smoke35.json（写しは beta_grid.json）。全構造・両系列で共通。観測や得点を理由に格子を変えていない。
- この結果は、内側の得点 J(h)（外側 fold の train3 だけから作る）だけを含む。**外側 held の得点は計算も保存もしていない**。J は選択に使った得点であり、選択後の性能ではない。構造の優劣・採用は、外側の評価（structure_search_128_outer.py、本実行の後）まで判断しない。
- 内側の各 fold は 2 濃度で学習し、端の濃度を外す内側 fold は外挿になる。外側（3 濃度で学習）とは問題が違い、選ぶ h がその違いに影響されうる（限界）。
- J(h, β) = 内側 3 fold × 選択用 seed 5 個の MSE の平均、J(h) = min_β。同点：β：J(h, β) 最小、同値なら大きい β。h：J(h) 最小、同値なら試行番号の小さい方
- TPE：optuna 4.3.0、論理評価番号 n の提案の直前に、seed = 基本 seed + n の新しい TPESampler を作って study.sampler に設定する（基本 seed は tpe_seeds.csv）。設定は plan.json（読み戻した実際の値）。
- 環境：複製環境 awa_vca_tpe。pip check は tensorflow 2.13.1 と typing_extensions 4.16.0 の非互換を報告する。この解析は tensorflow を使わない。環境全体に問題が無いとは確認していない（environment.json）。

## 評価の数
```
 series method structure  n_evaluations
current  sobol      S256             64
current  sobol      T128             64
current    tpe      S256             32
current    tpe      T128             32
   wide  sobol      S256             64
   wide  sobol      T128             64
   wide    tpe      S256             32
   wide    tpe      T128             32
```

## 記録・ユニークな h・状態の生成の数（manifest.json。計画どおりの全探索の予定）
- Sobol は 1 点の状態を 4 fold で共有する（記録は fold ごとに 1 件、ユニークな h と状態の生成は 1 回）。TPE は fold ごとに別の点（記録・h・状態の生成が 1 つずつ）。最初の n_init 点は TPE の共有の初期点で、記録は Sobol の stream にあり TPE の記録には数えない。512 は 256 の続き（同じ stream・同じ study）。
```
         構成      系列    評価の位置  記録の予定  ユニークなh  状態の生成  状態の実行回数
current_256 current   1..256  30240   18720  18720   300000
current_512 current 257..512  30720   19200  19200   307200
   wide_256    wide   1..256  30240   18720  18720   300000
   wide_512    wide 257..512  30720   19200  19200   307200
```
- 全探索の記録の合計の予定：121,920。この実行の記録：384。

## 試行の状態（stream ごとの表は stream_states.csv。COMPLETE・FAIL・中断の再試行を区別する）
- COMPLETE：評価が済み、記録がある試行（予算・選択の数え方の基準）。FAIL：中断で孤立した試行を再開のときに FAIL にしたもの（記録なし、同じ論理評価番号で再試行）。中断の再試行：events.jsonl の、記録の無いまま残って FAIL にした試行の数（orphan_retries）。completed_from_record：記録の後・tell の前に止まり、記録の J で COMPLETE に戻した試行の数。Sobol の stream は journal が無いので該当なし（NaN）。
```
 series method structure  n_records  journal_complete  journal_fail  journal_running  orphan_retries  completed_from_record
current  sobol      S256         64               NaN           NaN              NaN             NaN                    NaN
current  sobol      T128         64               NaN           NaN              NaN             NaN                    NaN
current    tpe      S256         32              64.0           0.0              0.0             0.0                    0.0
current    tpe      T128         32              64.0           0.0              0.0             0.0                    0.0
   wide  sobol      S256         64               NaN           NaN              NaN             NaN                    NaN
   wide  sobol      T128         64               NaN           NaN              NaN             NaN                    NaN
   wide    tpe      S256         32              64.0           0.0              0.0             0.0                    0.0
   wide    tpe      T128         32              64.0           0.0              0.0             0.0                    0.0
```

## 予算に達した時点の選択の J（stream をまたいだ中央値・最小・最大。選択は selections.csv）
```
 series method structure  budget   median      min      max  count
current  sobol      S256      12 0.053822 0.039478 0.061762      5
current  sobol      S256      16 0.049948 0.039478 0.061762      4
current  sobol      T128      12 0.049798 0.040042 0.062803      5
current  sobol      T128      16 0.051743 0.040042 0.062803      4
current    tpe      S256      12 0.046559 0.039121 0.062234      3
current    tpe      S256      16 0.049411 0.039121 0.061319      4
current    tpe      T128      12  0.05646 0.040485 0.062059      3
current    tpe      T128      16 0.051537 0.039907 0.060688      4
   wide  sobol      S256      12 0.054417 0.040517 0.058606      5
   wide  sobol      S256      16 0.054417 0.040517 0.058606      5
   wide  sobol      T128      12 0.059384 0.041234  0.06094      5
   wide  sobol      T128      16 0.053373 0.041234 0.060096      4
   wide    tpe      S256      12 0.046239 0.039432 0.056832      3
   wide    tpe      S256      16 0.046239 0.039306 0.056706      3
   wide    tpe      T128      12 0.047094 0.040875 0.057902      3
   wide    tpe      T128      16 0.051132 0.039334 0.057902      4
```

## 保存の形式と容量
- streams/<系列>_<構造>_rep<反復>_<方法>_fold<fold>/evaluations.jsonl：1 評価 1 行。格子の点ごとの J(h, β)（j_beta）、内側 fold × seed × β の MSE（mse、(選択用 seed, 内側 fold 3, 格子の点数)）、tr(G)・観測 SD・予測 SD・診断 (a)(b)、時間の列。
- selections.jsonl：予算に達した時点の選択（h*・β*・J）。journal.log：TPE の study。stream.json：登録の記録。
- 集約の表（このスクリプト）：evaluations.csv（要約の列）、selections.csv、diagnostics_budget.csv、diagnostics_near_tied.csv。
```
             file  n_files  megabytes
evaluations.jsonl       32       5.21
 selections.jsonl       32       0.07
      journal.log       16       0.26
      stream.json       16       0.01
```
- evaluations.jsonl は 1 評価あたり約 13579 バイト。計画の全評価（107,520 行）の見積もりは約 1460 MB（JSONL を実測の比で外挿。CSV の要約・journal は別に数十 MB 以下の見込み）。

## 1 評価あたりの時間の平均 [s]（sec_state は状態の生成、sec_solve は読み出しの求解、sec_propose は TPE の提案、sec_register は TPE の登録）
```
method structure  sec_state  sec_solve  sec_propose  sec_register
 sobol      S256      0.645      1.054          NaN           NaN
 sobol      T128      0.471      0.414          NaN           NaN
   tpe      S256      0.564      1.043        0.017         0.001
   tpe      T128      0.390      0.413        0.029         0.001
```

## 診断（保存だけ。予算・範囲・選択を変えない）
- 評価ごとの診断（evaluations.csv）：trace_ratio（β·d/tr G）、sd_ratio（低分散の比、0.01 未満を印）、n_low_variance（内側 15 個のうち印の数）。印の付いた評価：3 / 384。未定義の理由が付いた評価：0。
- 延長の目安・境界の指標：diagnostics_budget.csv（64 行）。ほぼ tied の点：diagnostics_near_tied.csv（32 行）。
- 状態の大きさ（xS・xV の SD）は、選んだ h* での評価用 seed ごとの診断で、外側の評価のスクリプトで計算する。

## 未了
- 外側 held の評価・Ca の副評価・非入れ子の S1：structure_search_128_outer.py（探索をすべて確定した後。今回の承認の範囲外）。
