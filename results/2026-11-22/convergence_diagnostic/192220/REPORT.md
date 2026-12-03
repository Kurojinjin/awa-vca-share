# 収束条件を満たさなかった原因の診断（D1-a・D2-a、上流の点 0、β = 1e-2）

診断用の継続の設定（ftol = None、xtol = None、gtol = 1e-8、x_scale = "jac"、max_nfev = 400）。正式の推定・収束の規則は変えない。学習側の値は最適化の数値の診断だけに使い、検証・外側評価は読まず、採点しない。

## 条件
- 元の実行：`results/2026-11-22/record_cv_timing/191127/`（完全な終点を保存していないので、2 件を元の条件で再現し、記録した cost・nfev・njev・status と比べた）。
- D2-a の開始点：191127 の D1 の代表解（収束した終点が無く R = {S_C} のため、規則上 S_C）から作る。D1-b・D1-c は再計算していない。
- 上限：ワーカーの起動の直前から壁時計で 300 秒。実行中の処理も含めて外から止める。

## 作業
時間上限で止めた：False、t0 から 64.7 秒、終了コード 0。

| 作業 | 状態 | 時間（秒） | 結果の要約 |
|---|---|---|---|
| load_data | 完了 | 0.0 | {} |
| upstream:h0 | 完了 | 0.2 | {} |
| c_init:h0 | 完了 | 1.2 | {} |
| d1_special:h0 | 完了 | 0.0 | {"cost": 0.15717026143009005} |
| reproduce:D1-a | 完了 | 38.1 | {"status": 2, "nfev": 188, "njev": 170, "cost": 0.11382282552394997, "optimality": 0.00023032369755353463, "ratio": 0.00023032369755353463, "converged": false, "reproduced": true} |
| continue:D1-a | 完了 | 7.6 | {"status": 0, "nfev": 400, "njev": 15, "cost_start": 0.11382282552394997, "cost_end": 0.11382282542508293, "optimality_end": 1.2638668959574079e-07, "ratio_end": 1.2638668959574079e-07, "converged_by_formal_rule": false, "message": "The maximum number of function evaluations is exceeded."} |
| reproduce:D2-a | 完了 | 9.6 | {"status": 2, "nfev": 39, "njev": 38, "cost": 0.10192536455547616, "optimality": 6.0946119607520435e-06, "ratio": 6.0946119607520435e-06, "converged": false, "reproduced": true} |
| continue:D2-a | 完了 | 6.8 | {"status": 1, "nfev": 25, "njev": 25, "cost_start": 0.10192536455547616, "cost_end": 0.10192536312327166, "optimality_end": 9.825833491615262e-09, "ratio_end": 9.825833491615262e-09, "converged_by_formal_rule": true, "message": "`gtol` termination condition is satisfied."} |

途中の推移は trajectory.csv（465 行）。点ごとの勾配・列ノルム・範囲の中の位置・予測の変化は tasks.csv の result（before・after）。

## 何を支持し、何を支持しないか
- 1 つの学習集合・1 つの上流の点・1 つの β の 2 件での、最適化の数値の診断。他の条件での収束の様子は示さない。
- 継続の設定は診断用で、正式の規則の変更を意味しない。継続で比が基準に届いても、正式の判定は元の終点のまま。
