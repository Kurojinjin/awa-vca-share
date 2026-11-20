# 内側の fold 別の差（外側の評価の前に凍結）

- 探索：results/2026-11-11/153312_structure_search_128。J̄ = 探索の反復 3 の J(h*) の平均。Δ_inner = J̄_構造 − J̄_S128（fold ごと）。全部の対は inner_fold_delta.csv。
- 外側の評価（outer_evaluation_128.inner_outer_agreement）が、この表の符号と外側の Δ の符号の一致を数える。外側 held の観測・性能は使っていない。

## S128 との差の負の fold の数（4 つ中）

```
structure_b                   S256  T128  T128-both  T128-tied
series  search_method budget                                  
current sobol         256        4     3          4          4
                      512        4     4          4          4
        tpe           256        4     4          4          4
                      512        4     4          4          4
wide    sobol         256        4     4          4          4
                      512        4     4          4          4
        tpe           256        4     4          4          4
                      512        4     4          4          4
```
