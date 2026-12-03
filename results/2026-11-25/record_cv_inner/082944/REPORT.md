# 記録単位 CV の内側 3 fold：候補の学習と選択

分割セット 4・外側 fold 4 の外側学習 48 ペアの中の内側 3 fold。外側評価の 16 ペアの列は読んでいない（prepared/columns_read.json）。

## 条件
- 作業 527 件の状態：{'完了': 527}。試行 1 回、同時に動いた最大のプロセス数 4（processes = 4、各 1 スレッド）。
- 上流：single_reservoir 256 ノード、行列 seed 20261201 の 1 個、U 128 点（Sobol seed 2026112301）、U_D = U の先頭 2 点。B：128 → 128（独立リーク、読み出しは xV のみ の 128 特徴、U_B 128 点、seed 2026112302）。E：遅延 0〜399（400 特徴）。
- β（A・B・C・E）：35 点 1e-12〜100000。B_D = [1e-08, 1e-06, 0.0001, 0.01, 1.0]。G_v = [0.01, 0.023714, 0.056234, 0.133352, 0.316228, 0.749894, 1.778279, 4.216965, 10.0] s。
- D の当てはめ：{"ftol": 1e-08, "xtol": 1e-08, "gtol": 1e-06, "tol_opt": 1e-06, "max_nfev": 200, "continuation": {"ftol": null, "xtol": null, "gtol": 1e-06, "max_nfev": 200}}。同値の判定：1e-12・1e-09。
- 時間上限・SIGTERM は作業の状態（未完了・未着手）で、当てはめのラベル（最適化解・特殊解・未達のみ・無効）とは別。

## 状態の一致（固定の状態が作業の間で同一か）
- U_D の各 h の状態の sha256：{"0": {"n_tasks": 136, "n_distinct": 1, "identical": true}, "1": {"n_tasks": 136, "n_distinct": 1, "identical": true}, "2": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "3": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "4": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "5": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "6": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "7": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "8": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "9": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "10": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "11": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "12": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "13": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "14": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "15": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "16": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "17": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "18": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "19": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "20": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "21": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "22": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "23": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "24": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "25": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "26": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "27": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "28": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "29": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "30": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "31": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "32": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "33": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "34": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "35": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "36": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "37": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "38": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "39": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "40": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "41": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "42": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "43": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "44": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "45": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "46": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "47": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "48": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "49": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "50": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "51": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "52": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "53": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "54": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "55": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "56": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "57": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "58": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "59": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "60": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "61": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "62": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "63": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "64": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "65": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "66": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "67": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "68": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "69": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "70": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "71": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "72": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "73": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "74": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "75": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "76": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "77": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "78": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "79": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "80": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "81": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "82": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "83": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "84": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "85": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "86": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "87": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "88": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "89": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "90": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "91": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "92": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "93": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "94": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "95": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "96": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "97": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "98": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "99": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "100": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "101": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "102": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "103": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "104": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "105": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "106": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "107": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "108": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "109": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "110": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "111": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "112": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "113": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "114": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "115": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "116": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "117": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "118": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "119": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "120": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "121": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "122": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "123": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "124": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "125": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "126": {"n_tasks": 1, "n_distinct": 1, "identical": true}, "127": {"n_tasks": 1, "n_distinct": 1, "identical": true}}

## モデルごとの φ*（J_sel 最小、同値は β の大きい方 → 候補の番号の小さい方）

| model | status | n_candidates | n_eligible | index | j_sel | tie | beta | h | tau_v | beta_end | tau_end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 選択 | 4480 | 4480 | 435 | 0.9089 | False | 3.162e-05 | 12 |  | False |  |
| A_aux | 選択 | 10 | 10 | 6 | 0.9809 | False | 1e-06 | 1 |  | False |  |
| B | 選択 | 4480 | 4480 | 4361 | 0.8961 | False | 0.03162 | 124 |  | False |  |
| C | 選択 | 40320 | 40320 | 3830 | 0.9089 | False | 3.162e-05 | 12 | 0.02371 | False | False |
| C_aux | 選択 | 90 | 90 | 46 | 0.9809 | False | 1e-06 | 1 | 0.01 | False | True |
| E | 選択 | 35 | 35 | 23 | 0.9612 | False | 0.3162 |  |  | False |  |
| D1 | 選択 | 10 | 10 | 7 | 0.9168 | False | 0.0001 | 1 |  | False |  |
| D1_sens | 選択 | 10 | 10 | 7 | 0.9278 | False | 0.0001 | 1 |  | False |  |
| D2 | 選択 | 10 | 10 | 2 | 0.9222 | False | 0.0001 | 0 |  | False |  |
| D2_sens | 選択 | 10 | 10 | 2 | 0.9222 | False | 0.0001 | 0 |  | False |  |

参照（予測 0・学習の濃度別平均）の J_sel：ref_zero = 1.62077、ref_train_mean = 1.12464

## D の当てはめのラベル（fold × h × β の数。未完了は作業の状態で、ここには現れない）
- D1：{'最適化解': 24, '特殊解': 6}
- D2：{'最適化解': 21, '特殊解': 9}
- 第 1 段・継続の達成の分子と分母、met_first_order と solver_success は d_labels.csv・d_series.csv。

## 時間・メモリ（完了した作業）

| kind | n | seconds_sum | seconds_median | seconds_max | vm_hwm_kb_max |
|---|---|---|---|---|---|
| d_prep | 30 | 42.3 | 1.381 | 1.67 | 170068 |
| d1_fit | 90 | 3362 | 28.84 | 89.83 | 170068 |
| d1_select | 30 | 6.483 | 0.2092 | 0.3208 | 170068 |
| d2c_fit | 30 | 1301 | 27.04 | 106.6 | 170068 |
| d2ab_fit | 60 | 2344 | 22.1 | 104.5 | 202260 |
| d2_select | 30 | 7.673 | 0.2531 | 0.3156 | 170068 |
| e_ref | 1 | 0.8619 | 0.8619 | 0.8619 | 170068 |
| ac | 128 | 534.7 | 4.179 | 4.383 | 202260 |
| b | 128 | 39.35 | 0.3064 | 0.3216 | 202260 |

## 分母の警告（fold ごと）
- fold 1: {'W1': True, 'W2': False, 'W3': False}、fold 2: {'W1': False, 'W2': False, 'W3': False}、fold 3: {'W1': True, 'W2': False, 'W3': False}

## 何を支持し、何を支持しないか
- D の主の結果は、特殊解（S_C・S_D1）を含む固定の推定手順の全体としての J_sel。最適化解だけの内訳は診断で、それだけを選んで主の比較にしない。
- 上流の 2 点（D・補助）と行列 seed 1 個の結果で、構造一般の優劣や seed の安定性は言えない。
- 外側の得点は見ていない。ここで選んだ φ* の外側での再学習・評価は、承認の後の別の工程。
- cost の低下・警告なし・非有限値なしは、実装に不具合が無いことを意味しない。
