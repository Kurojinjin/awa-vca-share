"""Fig5AB の N2 の対応表 data/fig5_recordings.csv と data/fig5_no_stimulus.csv を作る（docs/fig5_transfer_plan.md 3・8 節）。

使い方（リポジトリの根から）:  python data/build_fig5_recordings.py

fig5_recordings.csv：濃度 10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵ の 96 記録、role = transfer（10⁻⁷ は使わない）。
fig5_no_stimulus.csv：濃度 0 の 19 記録、role = no_stimulus。log10_concentration は空欄（NaN）。
  刺激 u = log10 c + 10 が濃度 0 に定義されないため。数値を入れず、読む側（data.load_fig5_recordings）が空欄であることを確かめる。
fig5_refit_recordings.csv：濃度 10⁻⁹〜10⁻⁵ の 117 記録（10⁻⁷ を含む）、role = refit。Fig5AB の中で当てはめ直す検証用（docs/fig5_coupled_plan.md、2026-12-04）。
  前の 2 つの表は変えない（前の転移・較正が読む）。
data/recordings.csv には足さない（学習・評価の経路に入らないようにするため）。
1 行 = 1 記録。V と Ca は同じファイル名規則（paQuasAr3 ↔ GCaMP）と同じ列番号で対応する。
個体 ID・記録日は公開データに無いので unknown。列が互いに独立な個体であること、V と Ca の同じ列が同じ個体であることは確かめていない。
"""
import pandas as pd

FOLDER = "data/source/input/Original_Data_csv/Figure5/Figure5AB"
TRANSFER_CONCENTRATIONS = (-9, -8, -6, -5)
REFIT_CONCENTRATIONS = (-9, -8, -7, -6, -5)
OUTPUTS = {"transfer": "data/fig5_recordings.csv", "no_stimulus": "data/fig5_no_stimulus.csv", "refit": "data/fig5_refit_recordings.csv"}


def level_name(log10_c) -> str:
    """濃度の log10 → ファイル名の語尾。-9 → "10-9"、濃度 0（NaN）→ "0"。"""
    return "0" if pd.isna(log10_c) else f"10{int(log10_c)}"


def build_table(concentrations: tuple, role: str) -> pd.DataFrame:
    """濃度ごとの全列を 1 行ずつ。V と Ca の形が違えば止める。濃度 0 は concentrations = (NaN,)。"""
    rows = []
    for c in concentrations:
        level = level_name(c)
        v_file = f"{FOLDER}/paQuasAr3_N2_dia{level}.csv"
        ca_file = f"{FOLDER}/GCaMP_N2_dia{level}.csv"
        v = pd.read_csv(v_file, header=None)
        ca = pd.read_csv(ca_file, header=None)
        if v.shape != ca.shape:
            raise ValueError(f"V と Ca の形が違う: {v_file} {v.shape}, {ca_file} {ca.shape}")
        tag = "c0" if pd.isna(c) else f"c{int(c)}"
        for column in range(v.shape[1]):
            rows.append(dict(
                recording_id=f"Fig5AB_N2_{tag}_col{column:02d}",
                panel="Fig5AB", genotype="N2", promoter="gpa-4p", animal_id="unknown",
                log10_concentration=c, role=role,
                v_file=v_file, v_column=column, ca_file=ca_file, ca_column=column,
                n_frames=v.shape[0], dt_s=0.05,
            ))
    return pd.DataFrame(rows)


def main() -> None:
    tables = {"transfer": build_table(TRANSFER_CONCENTRATIONS, "transfer"),
              "no_stimulus": build_table((float("nan"),), "no_stimulus"),
              "refit": build_table(REFIT_CONCENTRATIONS, "refit")}
    for role, table in tables.items():
        table.to_csv(OUTPUTS[role], index=False)
        print(OUTPUTS[role], len(table))
        print(table.groupby(table.log10_concentration.fillna(-99)).size())


if __name__ == "__main__":
    main()
