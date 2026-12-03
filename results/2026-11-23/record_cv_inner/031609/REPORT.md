# 記録単位 CV の内側 3 fold：候補の学習と選択

分割セット 1・外側 fold 1 の外側学習 48 ペアの中の内側 3 fold。外側評価の 16 ペアの列は読んでいない（prepared/columns_read.json）。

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
| A | 選択 | 4480 | 4480 | 3232 | 0.5602 | False | 1e-06 | 92 |  | False |  |
| A_aux | 選択 | 10 | 10 | 5 | 0.6069 | False | 1e-08 | 1 |  | True |  |
| B | 選択 | 4480 | 4480 | 84 | 0.5575 | False | 1e-05 | 2 |  | False |  |
| C | 選択 | 40320 | 40320 | 29096 | 0.5594 | False | 3.162e-07 | 92 | 0.1334 | False | False |
| C_aux | 選択 | 90 | 90 | 55 | 0.6065 | False | 1e-08 | 1 | 0.05623 | True | False |
| E | 選択 | 35 | 35 | 24 | 0.7126 | False | 1 |  |  | False |  |
| D1 | 選択 | 10 | 10 | 5 | 0.5911 | False | 1e-08 | 1 |  | True |  |
| D1_sens | 選択 | 10 | 10 | 0 | 0.5971 | False | 1e-08 | 0 |  | True |  |
| D2 | 選択 | 10 | 10 | 2 | 0.5905 | False | 0.0001 | 0 |  | False |  |
| D2_sens | 選択 | 10 | 10 | 2 | 0.5905 | False | 0.0001 | 0 |  | False |  |

参照（予測 0・学習の濃度別平均）の J_sel：ref_zero = 1.21258、ref_train_mean = 0.696794

## D の当てはめのラベル（fold × h × β の数。未完了は作業の状態で、ここには現れない）
- D1：{'最適化解': 19, '特殊解': 11}
- D2：{'最適化解': 19, '特殊解': 11}
- 第 1 段・継続の達成の分子と分母、met_first_order と solver_success は d_labels.csv・d_series.csv。

## 時間・メモリ（完了した作業）

| kind | n | seconds_sum | seconds_median | seconds_max | vm_hwm_kb_max |
|---|---|---|---|---|---|
| d_prep | 30 | 41.44 | 1.372 | 1.442 | 169724 |
| d1_fit | 90 | 4589 | 58 | 89.63 | 169724 |
| d1_select | 30 | 6.406 | 0.2109 | 0.2753 | 169724 |
| d2c_fit | 30 | 1500 | 57.92 | 105.5 | 169724 |
| d2ab_fit | 60 | 2482 | 33.19 | 105.5 | 200636 |
| d2_select | 30 | 7.677 | 0.2554 | 0.2811 | 200636 |
| e_ref | 1 | 0.8645 | 0.8645 | 0.8645 | 169244 |
| ac | 128 | 528.3 | 4.133 | 4.369 | 201972 |
| b | 128 | 39.27 | 0.3067 | 0.3256 | 201972 |

## 分母の警告（fold ごと）
- fold 1: {'W1': True, 'W2': False, 'W3': False}、fold 2: {'W1': True, 'W2': False, 'W3': False}、fold 3: {'W1': True, 'W2': False, 'W3': False}

## 何を支持し、何を支持しないか
- D の主の結果は、特殊解（S_C・S_D1）を含む固定の推定手順の全体としての J_sel。最適化解だけの内訳は診断で、それだけを選んで主の比較にしない。
- 上流の 2 点（D・補助）と行列 seed 1 個の結果で、構造一般の優劣や seed の安定性は言えない。
- 外側の得点は見ていない。ここで選んだ φ* の外側での再学習・評価は、承認の後の別の工程。
- cost の低下・警告なし・非有限値なしは、実装に不具合が無いことを意味しない。

## 主のセッションの確認（2026-11-23、実行の後に追記。数値は d_labels.csv・d_series.csv・scores.csv・tasks.csv から）
- 起動前の修正：共有状態の一致を必須の検査にした（形・dtype・順序を固定した sha256。不一致は「共有状態の不一致で停止」で、最終の selection を作らない）。全体の壁時計の予算（limit_seconds）だけを実行の設定として再利用の照合から外した。今回の結果：shared_state_attempt1.json は consistent = true（U_D の各 h は 136 作業で同一）。
- 準備のデータ分離：prepared/data_separation.json。読んだのは外側学習 48 ペアの V の列だけ、外側評価 16 ペアとの ID・列の重なりは無し、各 fold は学習 32・検証 16。
- 作業：527 件すべて完了。「作らない」は 0 件（D1 の代表解は 30 件すべてが最適化解か特殊解だったので、D2-a・b の 60 件をすべて実行した）。失敗・非有限値・異常終了・SciPy の警告は 0。
- D の推定可能性（固定予算の中、系列 = 開始点、D1・D2 とも 90 系列）
  - 第 1 段で一次最適性の基準を満たした系列：D1 1/90、D2 0/90。第 1 段で評価回数の上限（status 0）：D1 46/90、D2 24/90。
  - 継続を行った系列：D1 89/90、D2 90/90。継続で基準を満たした系列：D1 46/89、D2 53/90。無効になった点は無い。
  - 代表解のラベル（当てはめ = fold × h × β、各 30）：D1 最適化解 19・特殊解 11（S_C 11）、D2 最適化解 19・特殊解 11（S_C 9・S_D1 2）。特殊解は h = 1 に多い（D1 で 15 件中 9、D2 で 15 件中 9）。
  - 特殊解を採用した当てはめでは、感度の版の代表解は全て有効・未達の継続の点（学習の L_T が特殊解より低い未達の点がある）。「最適化が特殊解に届かない」の印は D2 の 1 件（fold 1・h 1・β 1）。
- D の主の φ*：D1 = (h 1, β 1e-8)、fold のラベルは 最適化解・特殊解・最適化解（fold 2 の予測は S_C = C の初期解）。D2 = (h 0, β 1e-4)、3 fold とも最適化解。
- 診断（主の比較にしない）：3 fold とも最適化解の φ だけに限ると、D1 の最小は (h 0, β 1e-8) の J_sel 0.5971、D2 は主と同じ (h 0, β 1e-4) の 0.5905。
- 感度の版の φ*：D1_sens = (h 0, β 1e-8) 0.5971（主と違う φ）、D2_sens = 主と同じ (h 0, β 1e-4) 0.5905。
- 端の印：A_aux・C_aux・D1 の φ* は B_D の下端 β = 1e-8。主の A・B・C・E の β と、C の τ_v は端でない。
- 時間：経過 2,300 秒（38 分）、作業の実時間の合計 9,195 秒（2.6 コア時間）、同時のプロセスは最大 4、実効スレッドは全作業で 1、VmHWM の最大 202 MB。4 時間の上限には達していない。
- 分母：3 fold とも W1（10⁻⁹ で下限が効く）。W2・W3 は無し。
- 解釈の範囲：内側の得点は選択・開発用で、外側での汎化の性能ではない。A・B・C の主の J_sel の差（0.5575〜0.5602）は小さく、内側だけで順位を述べない。D と補助比較の差も、上流 2 点・行列 seed 1 個・分割 1 つの結果で、構造一般には広げない。
