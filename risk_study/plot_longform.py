"""Static figure for the paired comparisons in longform_results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

BASE = Path(__file__).resolve().parent
INK, MUTE = "#152E45", "#4F6678"
BLUE, ORANGE, GRID = "#096E86", "#BD5B20", "#DDE6EB"


def main():
    r = json.loads((BASE/"longform_results.json").read_text(encoding="utf8"))
    family = next((f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                               "SimHei", "PingFang SC"]
                   if f in {p.name for p in font_manager.fontManager.ttflist}), None)
    if not family:
        raise RuntimeError("A Chinese font such as Noto Sans CJK SC is required")
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(12.6, 7.6), facecolor="white")

    def label(x, y, t, size=12, color=INK, bold=False, align="left"):
        fig.text(x, y, t, fontsize=size, color=color, weight="bold" if bold else "normal",
                 ha=align, va="center")

    def rule(y):
        fig.add_artist(Line2D([.04,.96],[y,y],transform=fig.transFigure,color=GRID, lw=1))

    label(.04,.934,"长篇人物传记中的错误识别",22,bold=True)
    label(.04,.873,"FS-BIO   /   GPT-4.1 Mini     ·     181 个人物     ·     518 篇完整回答",12,MUTE)
    label(.685,.931,"●  TokenSAR",13,BLUE,True)
    label(.833,.931,"◆  等权平均",13,ORANGE,True)
    rule(.825)
    label(.04,.778,"评测单位",12,MUTE,True)
    label(.29,.778,"AUROC     越高越好",12,MUTE,True)
    label(.728,.778,"配对差值及 95% 区间",12,MUTE,True)
    rows = [("整篇传记","分段加权",r["biography"]), ("完整首段","原始加权",r["paragraph"]),
            ("单条陈述","全部",r["segment"]),
            ("重复陈述","另有 ≥ 2 篇近似表述",r["recurring"]),
            ("其余陈述","与上行来自同一批人物",r["other_same_people"])]
    ax = fig.add_axes([.29,.243,.398,.474])
    lo = min(item["auc"][m]["ci95"][0] for _,_,item in rows for m in ("LNPE","TokenSAR"))
    hi = max(item["auc"][m]["ci95"][1] for _,_,item in rows for m in ("LNPE","TokenSAR"))
    left, right = min(.3, np.floor(lo*10)/10), max(.8, np.ceil(hi*10)/10)
    ax.set(xlim=(left-.01,right+.01), ylim=(-.5,4.5), yticks=[])
    ticks = np.arange(left, right+.01, .1)
    ax.set_xticks(ticks, labels=[f"{x:.1f}" for x in ticks])
    ax.tick_params(axis="x",labelcolor=MUTE,length=0,labelsize=10,pad=7)
    for x in ticks:
        ax.axvline(x, color=MUTE if np.isclose(x,.5) else GRID,
                   linestyle="--" if np.isclose(x,.5) else "-",lw=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, (name, note, data) in enumerate(rows):
        y = 4-i
        h = .243 + (y+.5)*.474/5
        label(.04,h+.014,name,13,INK,True)
        label(.04,h-.02,f"{note}  ·  {data['n']:,}",10,MUTE)
        for method, offset, color, marker in [("TokenSAR",.135,BLUE,"o"),("LNPE",-.135,ORANGE,"D")]:
            stat = data["auc"][method]
            l,u = stat["ci95"]
            ax.plot([l,u],[y+offset]*2,color=color,lw=2)
            ax.plot(stat["value"],y+offset,marker=marker,color=color,markersize=7,markeredgecolor="white")
        delta = data["delta"]["TokenSAR"]
        l,u = delta["ci95"]
        label(.716,h,f"{delta['value']:+.4f}",12,INK,True)
        label(.799,h,f"[{l:+.4f}, {u:+.4f}]",11,MUTE)
    rule(.171)
    label(.04,.124,"横线为按人物重采样 3,000 次的 95% 区间。差值为 TokenSAR 减等权平均，虚线表示随机排序。",11,MUTE)
    label(.04,.075,"整篇和首段以过半陈述被自动判为 False 为正类。单条直接使用自动标签，证据不足也可能被判为 False。",11,MUTE)
    fig.savefig(BASE/"longform_comparison.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
