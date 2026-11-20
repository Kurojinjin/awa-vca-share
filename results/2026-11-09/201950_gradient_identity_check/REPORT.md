# 勾配の対応の補足検算（事後）

- スクリプト：`gradient_identity_check.py`。実行は 2026-11-09 20:19（JST）。最適化はしていない。test は読んでいない。
- 目的：`201853_ca_aggregated_check` では、J_aggᵀ r_agg と Jᵀ r の相対差が 4.7e−9（pilot）、3.1e−9（search_selected）で、事前の基準 1e−9 を超えた。その原因が差分の丸め誤差かどうかを確かめる。
- 方法：予測の差分 dŷ_c（feasible、h = 1e−5）を 1 回だけ作り、Jᵀ r = Σ_c dŷ_cᵀ Σ_i (ŷ_c − y_i) と J_aggᵀ r_agg = Σ_c n_c dŷ_cᵀ (ŷ_c − ȳ_c) の両方に、同じ dŷ_c を使う。
- 結果（`gradient_identity.csv`）：相対差は pilot 1.2e−12、search_selected 2.9e−13 で、基準を満たした。
- 結論：恒等式は数値的にも成り立つ。基準の超過は、2 つの残差をそれぞれ差分したことによる丸め誤差である。
- この検算は、基準の超過を見た後に追加したもの（事後の確認）である。
