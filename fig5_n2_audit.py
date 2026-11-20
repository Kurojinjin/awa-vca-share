"""Fig5AB の N2 の元時系列の監査（読むだけ。モデルは使わない）。

使い方：python fig5_n2_audit.py
対象：data/source/input/Original_Data_csv/Figure5/Figure5AB/ の N2（濃度 0・10⁻⁹〜10⁻⁵）の V（paQuasAr3）と Ca（GCaMP）。
      比べる相手として、Fig1D の N2（odr-10p）と Fig5AB の odr-3 も読む（重複の照合だけに使う）。
確かめること：
  1. ファイル：台帳の hash、xlsx（QIR の原本）と CSV の値の一致、形 (600 フレーム, 個体)、NaN・inf
  2. 正規化：刺激前の窓（フレーム 180–199、0–199）の平均が 1 か
  3. 重複：同じ列・比例した列（相関 > 0.999、ずらしなし）が、Fig5AB の N2 の中、odr-3、Fig1D との間にあるか
  4. 個体か平均か：刺激前（フレーム 0–199）の隣り合うフレームの差の SD を列ごとに比べる。n 個体の平均なら、雑音は約 1/√n に小さくなる
  5. V–Ca の列対応：濃度の平均を引いた残差を 1 s の Savitzky–Golay で平滑化し、同じ列番号どうしの相関を他の組と比べる
配列：CSV は (frames, individuals)。この中では (individuals, frames) に転置して扱う。
"""
import os
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from awa_vca import output
from awa_vca.data import file_sha256

CSV_DIR = "data/source/input/Original_Data_csv"
QIR_DIR = "data/source/input/QIR_7183604/extracted/Simultaneous imaging GEVI and GECI/Original Data"
MANIFEST = "data/source_manifest.csv"
FIG5_LEVELS = ["0", "10-9", "10-8", "10-7", "10-6", "10-5"]
FIG1D_LEVELS = ["10-9", "10-8", "10-7", "10-6", "10-5"]
PANEL_N = {"0": 19, "10-9": 17, "10-8": 30, "10-7": 21, "10-6": 29, "10-5": 18}   # 論文の図の n（旧 qir_audit の転記）
N_FRAMES = 600
FS = 20
SMOOTH = 21          # 1 s（奇数）
DUPLICATE_R = 0.999


def fig5_path(channel: str, genotype: str, level: str) -> str:
    return f"{CSV_DIR}/Figure5/Figure5AB/{channel}_{genotype}_dia{level}.csv"


def fig1d_path(channel: str, level: str) -> str:
    return f"{CSV_DIR}/Figure1/Figure1D/{channel}_dia{level}.csv"


def qir_xlsx(csv_path: str) -> str:
    """CSV に対応する QIR 原本の xlsx。"""
    rel = os.path.relpath(csv_path, CSV_DIR).replace("Figure5AB", "Figure5A,B").replace(".csv", ".xlsx")
    path = os.path.join(QIR_DIR, rel)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def read_csv(path: str) -> np.ndarray:
    """CSV (frames, individuals) → (individuals, frames)。見出しは無い。"""
    return pd.read_csv(path, header=None, float_precision="round_trip").to_numpy(float).T


def read_xlsx_first_sheet(path: str) -> np.ndarray:
    """xlsx の 1 枚目のシートの数値を (rows, cols) で読む（openpyxl が無いので XML を直接読む）。文字列のセルがあれば止める。"""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        sheets = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        root = ET.fromstring(z.read(sheets[0]))
    cells = {}
    for c in root.iter(f"{{{ns['m']}}}c"):
        if c.get("t") in ("s", "str", "inlineStr"):
            raise ValueError(f"{path}: 文字列のセル {c.get('r')}")
        v = c.find("m:v", ns)
        if v is None:
            continue
        col, row = re.fullmatch(r"([A-Z]+)(\d+)", c.get("r")).groups()
        j = 0
        for ch in col:
            j = j * 26 + ord(ch) - 64
        cells[(int(row) - 1, j - 1)] = float(v.text)
    shape = (max(r for r, _ in cells) + 1, max(c for _, c in cells) + 1)
    out = np.full(shape, np.nan)
    for (r, c), v in cells.items():
        out[r, c] = v
    return out


def file_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    """Fig5AB の N2 の 12 ファイルの、hash・形・値・xlsx との一致・刺激前の平均。"""
    rows = []
    for level in FIG5_LEVELS:
        for channel in ("paQuasAr3", "GCaMP"):
            path = fig5_path(channel, "N2", level)
            x = read_csv(path)
            xl = read_xlsx_first_sheet(qir_xlsx(path))
            pre_last = x[:, 180:200].mean(1)
            rows.append(dict(file=path, channel=channel, level=level, n_columns=x.shape[0], n_frames=x.shape[1], panel_n=PANEL_N[level],
                             sha256_matches_manifest=file_sha256(path) == manifest.loc[path, "sha256"],
                             xlsx_shape_matches=xl.shape == x.T.shape,
                             xlsx_max_abs_diff=float(np.abs(xl - x.T).max()) if xl.shape == x.T.shape else np.nan,
                             n_nonfinite=int((~np.isfinite(x)).sum()),
                             pre_180_199_mean_min=float(pre_last.min()), pre_180_199_mean_max=float(pre_last.max()),
                             pre_0_199_mean_min=float(x[:, :200].mean(1).min()), pre_0_199_mean_max=float(x[:, :200].mean(1).max()),
                             value_min=float(x.min()), value_max=float(x.max())))
    return pd.DataFrame(rows)


def all_columns() -> list:
    """照合の対象の全列：(panel, genotype, channel, level, column, 系列 (600,))。"""
    cols = []
    for channel in ("paQuasAr3", "GCaMP"):
        for genotype in ("N2", "odr-3"):
            for level in FIG5_LEVELS:
                for i, x in enumerate(read_csv(fig5_path(channel, genotype, level))):
                    cols.append(("Fig5AB", genotype, channel, level, i, x))
        for level in FIG1D_LEVELS:
            for i, x in enumerate(read_csv(fig1d_path(channel, level))):
                cols.append(("Fig1D", "N2", channel, level, i, x))
    return cols


def duplicates(cols: list) -> pd.DataFrame:
    """同じチャネルの中で、Fig5AB の N2 の列と、他の全列（N2 の他の列、odr-3、Fig1D）の組の完全一致と相関 > 0.999。"""
    rows = []
    for channel in ("paQuasAr3", "GCaMP"):
        same = [c for c in cols if c[2] == channel]
        x = np.array([c[5] for c in same])
        r = np.corrcoef(x)
        for a, ca in enumerate(same):
            if not (ca[0] == "Fig5AB" and ca[1] == "N2"):
                continue
            for b in range(len(same)):
                if b == a or (same[b][0] == "Fig5AB" and same[b][1] == "N2" and b < a):
                    continue
                exact = np.array_equal(x[a], x[b])
                if exact or r[a, b] > DUPLICATE_R:
                    cb = same[b]
                    rows.append(dict(channel=channel, level_a=ca[3], column_a=ca[4], panel_b=cb[0], genotype_b=cb[1], level_b=cb[3],
                                     column_b=cb[4], kind="exact" if exact else f"r>{DUPLICATE_R}", r=float(r[a, b])))
    return pd.DataFrame(rows, columns=["channel", "level_a", "column_a", "panel_b", "genotype_b", "level_b", "column_b", "kind", "r"])


def max_correlations(cols: list) -> pd.DataFrame:
    """Fig5AB の N2 の各列について、他の列との相関の最大（相手の種類ごと）。重複が無いことの幅を見る。"""
    rows = []
    for channel in ("paQuasAr3", "GCaMP"):
        same = [c for c in cols if c[2] == channel]
        r = np.corrcoef(np.array([c[5] for c in same]))
        np.fill_diagonal(r, -np.inf)
        groups = {"Fig5AB_N2": [i for i, c in enumerate(same) if c[0] == "Fig5AB" and c[1] == "N2"],
                  "Fig5AB_odr-3": [i for i, c in enumerate(same) if c[1] == "odr-3"],
                  "Fig1D_N2": [i for i, c in enumerate(same) if c[0] == "Fig1D"]}
        for name, idx in groups.items():
            best = r[np.ix_(groups["Fig5AB_N2"], idx)].max(1)
            rows.append(dict(channel=channel, partner=name, n_fig5_n2_columns=len(best), max_r_median=float(np.median(best)), max_r_max=float(best.max())))
    return pd.DataFrame(rows)


def noise_levels() -> pd.DataFrame:
    """列ごとの刺激前の隣接差の SD（雑音の大きさ）。最小 / 中央値が 1/√n に近い列があれば、平均の列の疑い。"""
    rows = []
    for level in FIG5_LEVELS:
        for channel in ("paQuasAr3", "GCaMP"):
            x = read_csv(fig5_path(channel, "N2", level))
            sd = np.diff(x[:, :200], axis=1).std(1)
            rows.append(dict(channel=channel, level=level, n=len(x), sd_min=float(sd.min()), sd_median=float(np.median(sd)), sd_max=float(sd.max()),
                             min_over_median=float(sd.min() / np.median(sd)), expected_if_mean=float(1 / np.sqrt(len(x) - 1))))
    return pd.DataFrame(rows)


def pairing(panel: str, level: str) -> dict:
    """V–Ca の列対応：濃度の平均を引いた残差を平滑化し、同じ列番号どうしの相関（対角）と他の組を比べる。"""
    path = (lambda ch: fig5_path(ch, "N2", level)) if panel == "Fig5AB" else (lambda ch: fig1d_path(ch, level))
    v, ca = read_csv(path("paQuasAr3")), read_csv(path("GCaMP"))
    if v.shape != ca.shape:
        raise ValueError(f"{panel} {level}: V {v.shape} と Ca {ca.shape} の形が違う")
    n = len(v)
    smooth = lambda x: savgol_filter(x - x.mean(0), SMOOTH, 2, axis=1)
    r = np.corrcoef(smooth(v), smooth(ca))[:n, n:]
    diag, off = np.diag(r), r[~np.eye(n, dtype=bool)]
    return dict(panel=panel, level=level, n=n, r_same_mean=float(diag.mean()), r_other_mean=float(off.mean()),
                frac_same_above_other_median=float(np.mean(diag > np.median(off))),
                top1=float(np.mean(r.argmax(1) == np.arange(n))), top1_chance=1 / n)


def report(files: pd.DataFrame, dups: pd.DataFrame, maxr: pd.DataFrame, pairs: pd.DataFrame, noise: pd.DataFrame) -> str:
    n_v = files[files.channel == "paQuasAr3"].set_index("level").n_columns
    n_ca = files[files.channel == "GCaMP"].set_index("level").n_columns
    lines = ["# Fig5AB の N2：元時系列の監査", "",
             "読むだけの監査（モデルは使っていない）。スクリプト：`fig5_n2_audit.py`。", "",
             "## 1. ファイル", "",
             "| 濃度 | V の列 | Ca の列 | 図の n | 台帳の hash | xlsx との最大差 | 非有限 |", "|---|---|---|---|---|---|---|"]
    for level in FIG5_LEVELS:
        f = files[files.level == level]
        lines.append(f"| {level} | {n_v[level]} | {n_ca[level]} | {PANEL_N[level]} | {'一致' if f.sha256_matches_manifest.all() else '不一致'} | "
                     f"{f.xlsx_max_abs_diff.max():.1e} | {int(f.n_nonfinite.sum())} |")
    lines += ["", f"- 全ファイル {files.n_frames.unique().tolist()} フレーム。",
              f"- 刺激前の窓（フレーム 180–199）の個体ごとの平均：{files.pre_180_199_mean_min.min():.6f}〜{files.pre_180_199_mean_max.max():.6f}。",
              f"- 刺激前の全体（フレーム 0–199）の平均：{files.pre_0_199_mean_min.min():.4f}〜{files.pre_0_199_mean_max.max():.4f}。", "",
              "## 2. 重複（同じチャネル、ずらしなし）", "",
              f"- 完全一致または相関 > {DUPLICATE_R} の組：{len(dups)} 件（files: duplicates.csv）。", "",
              "| チャネル | 相手 | 各列の最大相関の中央値 | 最大 |", "|---|---|---|---|"]
    for _, m in maxr.iterrows():
        lines.append(f"| {m.channel} | {m.partner} | {m.max_r_median:.3f} | {m.max_r_max:.3f} |")
    lines += ["", "## 3. 個体か平均か（刺激前の隣接差の SD）", "",
              f"- 最小 / 中央値の比：{noise.min_over_median.min():.2f}〜{noise.min_over_median.max():.2f}。平均の列なら約 1/√(n−1) = "
              f"{noise.expected_if_mean.min():.2f}〜{noise.expected_if_mean.max():.2f}（noise_levels.csv）。"]
    lines += ["", "## 4. V–Ca の列対応（残差相関、1 s の SG 平滑）", "",
              "| パネル | 濃度 | n | 同じ列 | 他の組 | 同じ列 > 他の中央値 | top1 | 偶然 |", "|---|---|---|---|---|---|---|---|"]
    for _, p in pairs.iterrows():
        lines.append(f"| {p.panel} | {p.level} | {p.n} | {p.r_same_mean:.3f} | {p.r_other_mean:.3f} | {p.frac_same_above_other_median:.2f} | "
                     f"{p.top1:.2f} | {p.top1_chance:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    manifest = pd.read_csv(MANIFEST).set_index("path")
    with output.run_folder("fig5_n2_audit", "Fig5AB の N2 の元時系列の監査（読むだけ）") as folder:
        files = file_rows(manifest)
        cols = all_columns()
        dups, maxr = duplicates(cols), max_correlations(cols)
        noise = noise_levels()
        noise.to_csv(os.path.join(folder, "noise_levels.csv"), index=False)
        pairs = pd.DataFrame([pairing("Fig5AB", lv) for lv in FIG5_LEVELS] + [pairing("Fig1D", lv) for lv in FIG1D_LEVELS])
        files.to_csv(os.path.join(folder, "files.csv"), index=False)
        dups.to_csv(os.path.join(folder, "duplicates.csv"), index=False)
        maxr.to_csv(os.path.join(folder, "max_correlations.csv"), index=False)
        pairs.to_csv(os.path.join(folder, "pairing.csv"), index=False)
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(report(files, dups, maxr, pairs, noise))
        print(open(os.path.join(folder, "REPORT.md")).read())


if __name__ == "__main__":
    main()
