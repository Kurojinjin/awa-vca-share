# structure_search_smoke：128 ノード基準の構造・探索範囲・最適化方法の探索（内側の得点だけ）

- 条件：N2・Fig1D・train 4 濃度・密度 0.2・スペクトル半径 0.9・128 ノード基準・入れ子の濃度 LOCO
- 計画：docs/structure_search_128_plan.md（確定版）。目的：128 ノード基準の構造・探索の探索（系列 ['AB', 'C']、構造 ['T128', 'S128']、反復 [1]、fold [1]、n_init 8）
- この結果は、内側の得点 J(h)（外側 fold の train3 だけから作る）だけを含む。**外側 held の得点は計算も保存もしていない**。J は選択に使った得点であり、選択後の性能ではない。構造の優劣・採用は、外側の評価（structure_search_128_outer.py、本実行の後）まで判断しない。
- 内側の各 fold は 2 濃度で学習し、端の濃度を外す内側 fold は外挿になる。外側（3 濃度で学習）とは問題が違い、選ぶ h がその違いに影響されうる（限界）。
- J(h, β) = 内側 3 fold × 選択用 seed 5 個の MSE の平均、J(h) = min_β。同点：β：J(h, β) 最小、同値なら大きい β。h：J(h) 最小、同値なら試行番号の小さい方
- TPE：optuna 4.3.0、試行 n の提案の前に、seed = 基本 seed + n の新しい TPESampler を作る。設定は plan.json（読み戻した実際の値）。
- 環境：複製環境 awa_vca_tpe。pip check は tensorflow 2.13.1 と typing_extensions 4.16.0 の非互換を報告する。この解析は tensorflow を使わない。環境全体に問題が無いとは確認していない（environment.json）。

## 評価の数
```
series method structure  n_evaluations
    AB  sobol      S128             32
    AB  sobol      T128             32
     C  sobol      S128             32
     C  sobol      T128             32
```

## 予算に達した時点の選択の J（stream をまたいだ中央値・最小・最大。選択は selections.csv）
```
series method structure  budget   median      min      max  count
    AB  sobol      S128      16 0.062578 0.062578 0.062578      1
    AB  sobol      S128      32 0.062578 0.062578 0.062578      1
    AB  sobol      T128      16 0.063784 0.063784 0.063784      1
    AB  sobol      T128      32 0.063784 0.063784 0.063784      1
     C  sobol      S128      16 0.063328 0.063328 0.063328      1
     C  sobol      S128      32 0.062576 0.062576 0.062576      1
     C  sobol      T128      16 0.064455 0.064455 0.064455      1
     C  sobol      T128      32 0.064455 0.064455 0.064455      1
```

## 保存の形式と容量
- streams/<系列>_<構造>_rep<反復>_<方法>_fold<fold>/evaluations.jsonl：1 評価 1 行。J(h, β) の 10 値（j_beta）、内側 fold × seed × β の MSE（mse、(5, 3, 10)）、tr(G)・観測 SD・予測 SD・診断 (a)(b)、時間の列。
- selections.jsonl：予算に達した時点の選択（h*・β*・J）。journal.log：TPE の study。stream.json：登録の記録。
- 集約の表（このスクリプト）：evaluations.csv（要約の列）、selections.csv、diagnostics_budget.csv、diagnostics_near_tied.csv。
```
             file  n_files  megabytes
evaluations.jsonl        4       0.67
 selections.jsonl        4       0.00
      journal.log        0       0.00
      stream.json        0       0.00
```
- evaluations.jsonl は 1 評価あたり約 5209 バイト。計画の全評価（76,800 行）の見積もりは約 400 MB（JSONL を実測の比で外挿。CSV の要約・journal は別に数十 MB 以下の見込み）。

## 1 評価あたりの時間の平均 [s]（sec_state は状態の生成、sec_solve は読み出しの求解、sec_propose は TPE の提案、sec_register は TPE の登録）
```
method structure  sec_state  sec_solve sec_propose sec_register
 sobol      S128      0.235      0.142         NaN          NaN
 sobol      T128      0.483      0.143         NaN          NaN
```

## 診断（保存だけ。予算・範囲・選択を変えない）
- 評価ごとの診断（evaluations.csv）：trace_ratio（β·d/tr G）、sd_ratio（低分散の比、0.01 未満を印）、n_low_variance（内側 15 個のうち印の数）。印の付いた評価：0 / 128。未定義の理由が付いた評価：0。
- 延長の目安・境界の指標：diagnostics_budget.csv（8 行）。ほぼ tied の点：diagnostics_near_tied.csv（4 行）。
- 状態の大きさ（xS・xV の SD）は、選んだ h* での評価用 seed ごとの診断で、外側の評価のスクリプトで計算する。

## 未了
- 外側 held の評価・Ca の副評価・非入れ子の S1：structure_search_128_outer.py（探索をすべて確定した後。今回の承認の範囲外）。
