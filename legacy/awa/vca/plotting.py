"""図の共通設定（旧リポジトリ experiments/fig2_properties/common.py の setup_plot と同じ）。"""
import os


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    p = "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"
    if os.path.exists(p):
        fm.fontManager.addfont(p); plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    return plt
