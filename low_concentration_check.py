"""10⁻⁹ の分母・雑音と、Ca の基線の下がり（褪色）の記述（2026-12-02、利用者の指示）。

当てはめはしない。Fig1D・N2 の 64 記録（対応表に載ったもの）を全部使った記述で、fold の学習側の値ではない。
- 分母：record_cv_objective.denominators と同じ a_c・a_floor・d_c。
- 雑音：濃度内の記録のばらつき（窓の各フレームの分散の平均）を d_c² で割ったもの。
  評価平均の揺れは、評価側の記録数を n_c/4（20 fold の分け方の 1/4）として概算する。
- 褪色：濃度平均の刺激前（フレーム 0〜199）に直線を当て、窓（200〜599）へ延ばした値と、観測の平均を区間ごとに並べる。
  記録ごとの刺激前の傾きも、濃度ごとに分位で並べる。
V′・Ca′ は記録ごとに刺激前の平均を引いたもの（v_ca_record_covariation.load）。
"""
import os

import numpy as np
import pandas as pd

from awa_vca import check_folder
from awa_vca import record_cv_objective as ro
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.plot import _pyplot
from v_ca_record_covariation import load

FS = 20.0                      # Hz
PRE = slice(0, 200)            # 刺激前のフレーム
SEGMENTS = [(150, 200), (200, 250), (250, 400), (400, 500), (500, 600)]  # 区間（フレーム）
EVAL_FRACTION = 0.25           # 評価側の記録の割合（20 fold の分け方）


def pre_line(trace: np.ndarray) -> tuple:
    """trace (600,) の刺激前に直線を当てる。返り値：(傾き [1/s], 切片)。時刻は秒。"""
    t = np.arange(600) / FS
    slope, intercept = np.polyfit(t[PRE], trace[PRE], 1)
    return float(slope), float(intercept)


def denominator_rows(name: str, y: np.ndarray, log10_c: np.ndarray, concentrations: list) -> list:
    """y (records, 600) → 濃度ごとの分母と雑音の行。"""
    den = ro.denominators(y, log10_c, concentrations, 1.0, 100.0)
    rows = []
    for i, c in enumerate(concentrations):
        records = y[log10_c == c]
        n = len(records)
        variance = float(records[:, 200:600].var(axis=0, ddof=1).mean())
        d2 = den["d"][i] ** 2
        rows.append(dict(output=name, log10_c=c, n=n, a=den["a"][i], a_floor=den["a_floor"], d=den["d"][i],
                         floor_active=bool(den["floor_active"][i]), weight_vs_1e5=float(den["d"][-1] ** 2 / d2),
                         record_var_over_d2=variance / d2, eval_noise_over_d2=variance / (n * EVAL_FRACTION) / d2))
    total = sum(r["eval_noise_over_d2"] for r in rows)
    for r in rows:
        r["share_of_noise"] = r["eval_noise_over_d2"] / total
    return rows


def bleaching_rows(name: str, y: np.ndarray, log10_c: np.ndarray, concentrations: list) -> list:
    """濃度平均の区間ごとの値と、刺激前の直線を延ばした値。記録ごとの刺激前の傾きの分位。"""
    t = np.arange(600) / FS
    rows = []
    for c in concentrations:
        records = y[log10_c == c]
        mean = records.mean(axis=0)
        slope, intercept = pre_line(mean)
        line = slope * t + intercept
        record_slopes = np.array([pre_line(r)[0] for r in records])
        row = dict(output=name, log10_c=c, n=len(records), pre_slope_mean_trace=slope,
                   record_slope_q25=float(np.quantile(record_slopes, 0.25)),
                   record_slope_median=float(np.median(record_slopes)),
                   record_slope_q75=float(np.quantile(record_slopes, 0.75)))
        for a, b in SEGMENTS:
            row[f"obs_{a}_{b}"] = float(mean[a:b].mean())
            row[f"line_{a}_{b}"] = float(line[a:b].mean())
        rows.append(row)
    return rows


def figure(ca: np.ndarray, log10_c: np.ndarray, concentrations: list, path: str) -> None:
    """Ca′ の濃度平均と、刺激前の直線を窓へ延ばしたもの。"""
    plt = _pyplot()
    t = np.arange(600) / FS
    fig, axes = plt.subplots(1, len(concentrations), figsize=(3.2 * len(concentrations), 3), sharex=True)
    for ax, c in zip(axes, concentrations):
        mean = ca[log10_c == c].mean(axis=0)
        slope, intercept = pre_line(mean)
        ax.plot(t, mean, color="0.2", lw=1, label="観測の平均")
        ax.plot(t, slope * t + intercept, color="tab:red", lw=1, ls="--", label="刺激前の直線を延長")
        ax.axvspan(10, 20, color="0.9")
        ax.set_title(f"Ca′ 10^{int(c)}")
        ax.set_xlabel("時刻 [s]")
    axes[0].set_ylabel("Ca′（F/F0、刺激前の平均を引く）")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(den: pd.DataFrame, bleach: pd.DataFrame) -> str:
    show_den = den[["output", "log10_c", "n", "a", "d", "floor_active", "weight_vs_1e5", "eval_noise_over_d2", "share_of_noise"]]
    show_bleach = bleach[["output", "log10_c", "pre_slope_mean_trace", "record_slope_q25", "record_slope_median",
                          "record_slope_q75"] + [f"obs_{a}_{b}" for a, b in SEGMENTS] + [f"line_{a}_{b}" for a, b in SEGMENTS[1:]]]
    return "\n".join([
        "# 10⁻⁹ の分母・雑音と、Ca の基線の下がりの記述",
        "",
        "- 目的：損失 J に 10⁻⁹ を他の 4 濃度と等しく入れることの影響と、Ca の褪色の形を、数値で残す（2026-12-02、利用者の指示）。",
        "- データ：Fig1D・N2 の 64 記録すべて。fold の学習側ではなく全体の記述。当てはめはしない。",
        "- 評価平均の揺れは、評価側の記録数を n_c/4 として概算した（濃度内の分散 ÷ 評価の記録数 ÷ d_c²）。",
        "- 傾きの単位は 1/s（Ca′ は F/F0 の単位）。line_* は濃度平均の刺激前に当てた直線を延ばした値、obs_* は観測の平均。",
        "",
        "## 分母と雑音",
        "",
        markdown_table(show_den),
        "",
        "## 褪色（刺激前の傾きと区間ごとの平均）",
        "",
        markdown_table(show_bleach),
        "",
        "![Ca の平均と刺激前の直線](ca_baseline.png)",
        "",
        "## 読み方（記述。結論は利用者と決める）",
        "",
        "- weight_vs_1e5：1/d_c² の重みが 10⁻⁵ の何倍か。",
        "- share_of_noise：評価平均の揺れの合計のうち、その濃度が占める割合。当てはめでは下げられない誤差の目安。",
        "- 10⁻⁹ の Ca は、obs と line を比べて、直線の外挿で褪色を表せるかを見る。",
        "- 限界：雑音は全 64 記録からの概算で、fold ごとの分母とは一致しない。記録ごとの傾きは 200 フレームの直線で、揺れを含む。",
    ])


def main() -> None:
    v, ca, log10_c, _ = load()
    concentrations = sorted(set(log10_c.tolist()))
    with check_folder.run_folder("low_concentration_check", "10⁻⁹ の分母・雑音と Ca の基線の下がり（褪色）の記述") as folder:
        den = pd.DataFrame(denominator_rows("V", v, log10_c, concentrations) + denominator_rows("Ca", ca, log10_c, concentrations))
        bleach = pd.DataFrame(bleaching_rows("V", v, log10_c, concentrations) + bleaching_rows("Ca", ca, log10_c, concentrations))
        den.to_csv(os.path.join(folder, "denominators.csv"), index=False)
        bleach.to_csv(os.path.join(folder, "bleaching.csv"), index=False)
        figure(ca, log10_c, concentrations, os.path.join(folder, "ca_baseline.png"))
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(report(den, bleach) + "\n")
        print(folder)


if __name__ == "__main__":
    main()
