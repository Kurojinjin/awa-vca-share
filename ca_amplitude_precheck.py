"""Ca 計画 第 4.0 版 付録 B1 の振幅・遅れの事前検査だけを、全 20 fold で実行して保存する（外側学習 48 の Ca だけを読む。当てはめ・合成なし）。

ca_prior_sensitivity_v4.precheck_amplitude_delay をそのまま呼ぶ。a ≤ 0 の記録があれば、表を書いた後に止まる（結果フォルダは「失敗」と記録される）。
使い方：python ca_amplitude_precheck.py configs/ca_prior_sensitivity_v4.json
"""
import sys

import ca_prior_sensitivity_v4 as v4
from awa_vca.check_folder import run_folder


def main(config_path: str) -> int:
    config = v4.load_config(config_path)
    with run_folder("ca_amplitude_precheck", "Ca 第 4.0 版 付録 B1：振幅・遅れの事前検査（全 20 fold、外側学習の Ca だけ）") as out:
        print(out, flush=True)
        v4.precheck_amplitude_delay(config, v4.tasks_for(config), out)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使い方: python ca_amplitude_precheck.py <設定>")
    sys.exit(main(sys.argv[1]))
