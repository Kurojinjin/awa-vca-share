"""今回使う記録の対応表 data/recordings.csv を作る（Fig1D N2、odr-10p、5 濃度）。

使い方（リポジトリの根から）:  python data/build_recordings.py

1 行 = 1 記録（1 個体 × 1 濃度）。V と Ca は同じファイル名規則（paQuasAr3 ↔ GCaMP）と同じ列番号で対応する。
個体 ID・記録日は公開データに無いので unknown。列番号が同じであることは「同じ個体」の根拠として公開データの構成に従うだけで、
個体の同定を確かめたものではない（旧リポジトリ output/data_integrity_audit/pairing.csv で残差相関を確認済み）。
role：train（10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵）と test（10⁻⁷）。旧 pilot・探索と同じ割当。
"""
import pandas as pd

FOLDER = "data/source/input/Original_Data_csv/Figure1/Figure1D"
TEST = {-7}
CONCENTRATIONS = (-9, -8, -7, -6, -5)


def main() -> None:
    rows = []
    for c in CONCENTRATIONS:
        v_file = f"{FOLDER}/paQuasAr3_dia10{c}.csv"
        ca_file = f"{FOLDER}/GCaMP_dia10{c}.csv"
        v = pd.read_csv(v_file, header=None)
        ca = pd.read_csv(ca_file, header=None)
        if v.shape != ca.shape:
            raise ValueError(f"V と Ca の形が違う: {v_file} {v.shape}, {ca_file} {ca.shape}")
        for column in range(v.shape[1]):
            rows.append(dict(
                recording_id=f"Fig1D_N2_c{c}_col{column:02d}",
                panel="Fig1D", genotype="N2", promoter="odr-10p", animal_id="unknown",
                log10_concentration=c, role="test" if c in TEST else "train",
                v_file=v_file, v_column=column, ca_file=ca_file, ca_column=column,
                n_frames=v.shape[0], dt_s=0.05,
            ))
    table = pd.DataFrame(rows)
    table.to_csv("data/recordings.csv", index=False)
    print(table.groupby(["log10_concentration", "role"]).size())


if __name__ == "__main__":
    main()
