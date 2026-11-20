"""パネル台帳と刺激の定義（docs/FOUNDATION_CHECKS_SPEC.md P1）。

同時観測データ（Tokunaga et al. 2024, QIR 10.48708/7183604）の各パネルについて、
プロモータ・撮影速度・濃度・系統・同じパネルの対照・CSV のパスを 1 か所で定義する。
プロモータと strain の出典は results/qir_audit/DATASET_MAP_FINAL.md（§1, §2, §6）。

版（docs/NAMING_AND_VERSIONING.md）: 群の定義や読み込みの結果が変わる変更で版を上げ、HISTORY に 1 行追記する。

import しても何も実行しない。
"""
import os
import numpy as np
import pandas as pd

VERSION = "ver2"
HISTORY = {
    "ver1": "初版（コミット b697fe8）。Fig 4A・4B・4C は濃度不明（条件 None）",
    "ver2": "Fig 4A・4B・4C の濃度を 10⁻⁶ に確定（元データの関係教授に確認、2026-10-01）。条件 None → -6",
}

CSV = "input/Original_Data_csv"
QIR = "input/QIR_7183604/extracted/Simultaneous imaging GEVI and GECI/Original Data"

# promoter_evidence: EXPLICIT = 論文・QIR に明記 / RULE_DERIVED = Methods の規則文から導出
PANELS = {
    "Fig1D": dict(promoter="odr-10p", promoter_evidence="EXPLICIT", fs=20, stimulus="single_pulse",
                  groups={("N2", c): f"{CSV}/Figure1/Figure1D/paQuasAr3_dia10-{-c}.csv" for c in (-5, -6, -7, -8, -9)}),
    "Fig1E": dict(promoter="gpa-4p", promoter_evidence="EXPLICIT", fs=20, stimulus="single_pulse",
                  groups={("N2", None): f"{CSV}/Figure1/Figure1E/N2_paQuasAr3.csv",
                          ("odr-10", None): f"{CSV}/Figure1/Figure1E/odr-10_paQuasAr3.csv"}),
    "Fig2": dict(promoter="ZC334.13p", promoter_evidence="EXPLICIT", fs=250, stimulus="single_pulse",
                 groups={("N2", c): f"{CSV}/Figure2/paQuasAr3_dia10-{-c}.csv" for c in (-3, -4, -5, -6, -7, -8, -9)}),
    "Fig3": dict(promoter="odr-10p", promoter_evidence="RULE_DERIVED", fs=20, stimulus="three_pulses",
                 groups={("N2", s): f"{CSV}/Figure3/paQuasAr3_dia10{s}.csv" for s in ("-6_-6_-6", "-6_-7_-8", "-8_-7_-6")}),
    "Fig4A": dict(promoter="odr-10p", promoter_evidence="EXPLICIT", fs=20, stimulus="single_pulse",
                  groups={("N2", -6): f"{CSV}/Figure4/Figure4A/paQuasAr3_N2.csv",
                          ("egl-19", -6): f"{CSV}/Figure4/Figure4A/paQuasAr3_egl-19.csv"}),
    "Fig4B": dict(promoter="odr-10p", promoter_evidence="RULE_DERIVED", fs=20, stimulus="single_pulse",
                  groups={("N2", -6): f"{CSV}/Figure4/Figure4B/paQuasAr3_N2.csv",
                          ("unc-2", -6): f"{CSV}/Figure4/Figure4B/paQuasAr3_unc-2.csv"}),
    "Fig4C": dict(promoter="gpa-4p", promoter_evidence="EXPLICIT", fs=20, stimulus="single_pulse",
                  groups={("N2", -6): f"{CSV}/Figure4/Figure4C/paQuasAr3_N2.csv",
                          ("osm-9", -6): f"{CSV}/Figure4/Figure4C/paQuasAr3_osm-9.csv"}),
    "Fig5": dict(promoter="gpa-4p", promoter_evidence="EXPLICIT", fs=20, stimulus="single_pulse",
                 groups={**{(g, c): f"{CSV}/Figure5/Figure5AB/paQuasAr3_{g}_dia10-{-c}.csv"
                            for g in ("N2", "odr-3") for c in (-5, -6, -7, -8, -9)},
                         **{(g, "none"): f"{CSV}/Figure5/Figure5AB/paQuasAr3_{g}_dia0.csv" for g in ("N2", "odr-3")}}),
    "S2A": dict(promoter="odr-10p", promoter_evidence="RULE_DERIVED", fs=20, stimulus="adapted_single_pulse",
                groups={("N2", c): f"{QIR}/Supplemental Figure2/Supplemental Figure2A/paQuasAr3-adp-dia10{c}.xlsx"
                        for c in (-5, -6, -7, -8)}),
    "S2B": dict(promoter="odr-10p", promoter_evidence="RULE_DERIVED", fs=20, stimulus="single_pulse_pyrazine",
                groups={("N2", c): f"{QIR}/Supplemental Figure2/Supplemental Figure2B/paQuasAr3_PZ10_{-c}.xlsx"
                        for c in (-5, -6, -7, -8)}),
}
# 各変異体の対照（同じパネルの N2）。results/qir_audit/DATASET_MAP_FINAL.md §6
CONTROL = {"egl-19": "Fig4A", "unc-2": "Fig4B", "osm-9": "Fig4C", "odr-10": "Fig1E", "odr-3": "Fig5"}
# 濃度が公表されていないパネル（QIR 監査の CF09）。
# Fig 4A・4B・4C は 10⁻⁶。論文には記載が無いが、元データの関係教授に確認済み（2026-10-01、利用者経由）。
# Fig 1E は未確認のまま。
CONC_UNKNOWN = {"Fig1E"}


def amplitude(log10_c):
    """刺激の振幅 = log10(濃度) + 10。濃度 0 は "none" で 0。不明は None で 0 にしない。

    awa/data/read_json.py の表 {"-5":5, "-6":4, "-7":3, "-8":2, "-9":1} はこの式と一致する。
    """
    if log10_c is None:
        return None
    if log10_c == "none":
        return 0.0
    return float(log10_c) + 10.0


# 命名が規則（paQuasAr3 → GCaMP）に従わない Ca のファイル
CA_OVERRIDE = {f"{CSV}/Figure1/Figure1E/odr-10_paQuasAr3.csv": f"{CSV}/Figure1/Figure1E/odr-10-GCaMP.csv"}


def ca_path(path):
    return CA_OVERRIDE.get(path, path.replace("paQuasAr3", "GCaMP"))


def load(path):
    """(個体, 時間) の V と Ca を返す。V と Ca は同じ列番号＝同じ個体（DATA_ANALYSIS_SPEC P0-1）。"""
    ca = ca_path(path)
    if path.endswith(".csv"):
        V = pd.read_csv(path, header=None).values.T.astype(float)
        C = pd.read_csv(ca, header=None).values.T.astype(float)
    else:
        rd = lambda p: pd.read_excel(p, header=None).apply(pd.to_numeric, errors="coerce") \
            .dropna(how="all").dropna(axis=1, how="all").values.T.astype(float)
        V, C = rd(path), rd(ca)
    assert V.shape == C.shape, f"{path}: V と Ca の形が違う {V.shape} {C.shape}"
    return V, C


def inventory():
    """全パネル・全群の一覧（存在確認と個体数）。"""
    rows = []
    for p, d in PANELS.items():
        for (g, c), path in d["groups"].items():
            rows.append(dict(panel=p, genotype=g, cond=c, promoter=d["promoter"], promoter_evidence=d["promoter_evidence"],
                             fs=d["fs"], stimulus=d["stimulus"], conc_known=p not in CONC_UNKNOWN,
                             control_panel=CONTROL.get(g, p if g == "N2" else None), path=path,
                             exists=os.path.exists(path) and os.path.exists(ca_path(path))))
    return pd.DataFrame(rows)
