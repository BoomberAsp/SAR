"""Plot out-of-fold risk prediction performance, not oracle information bounds."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    def read(name):
        return json.loads((root/f"information_{name}.json").read_text(encoding="utf8"))

    n, b, extra = read("numbers")["crossfit"], read("biographies")["crossfit"], read("controls")["selection"]
    family = next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei")
                  if f in {x.name for x in font_manager.fontManager.ttflist})
    plt.rcParams.update({"font.family":family, "axes.unicode_minus":False})
    fig = plt.figure(figsize=(12,8), facecolor="white")
    dark, gray, rule = "#172F48","#485F72","#DDE6ED"
    num, bio, strong = "#3F6499","#037972","#B65226"

    def label(x, y, t, size=11, c=dark, bold=False, ha="left"):
        fig.text(x,y,t,va="center",ha=ha,color=c,fontsize=size,
                 weight="bold" if bold else "normal")

    def divider(y):
        fig.add_artist(Line2D([.045,.955],[y,y],transform=fig.transFigure,color=rule))

    label(.045,.94,"哪些信号帮助预测下一次回答的出错风险？",21,dark,True)
    label(.045,.882,"五折交叉验证    /    留出回答独立判分    /    按题配对重采样 2,000 次",11,gray)
    divider(.838)
    label(.045,.793,"校准后解释的题间风险方差比例",14,dark,True)
    for x, title, clr, dataset, suffix in [(.24,"数字题  ·  DeepSeek",num,n,"8"),
                                           (.695,"传记  ·  GPT-4.1 Mini",bio,b,"3")]:
        label(x,.737,title,11,clr,True)
        for i,(k,t) in enumerate([("LNPE","等权负对数概率"),("T","TokenSAR"),("SAR","SAR")]):
            val = dataset["models"][k+suffix]["fraction"]
            y = .676-.065*i
            label(x-.19,y,t)
            for f,color in [(1,"#EDF2F6"),(val/.35,clr)]:
                fig.add_artist(Line2D([x,x+.18*f],[y,y],transform=fig.transFigure,
                                      color=color,lw=12,solid_capstyle="butt"))
            label(x+.20,y,f"{val:.1%}",11,clr,True)
    divider(.498)
    label(.045,.452,"给 SAR 增加信号后，风险均方误差降低了多少？",14,dark,True)
    label(.95,.45,"正值表示改善",10,gray,ha="right")
    entries = [
        (n,"SAR8 -> SAR8+check","数字题","两次自我复核",num),
        (n,"SAR8 -> SAR8+H","数字题","候选数字的经验熵",num),
        (b,"SAR3 -> SAR3+length","传记","平均 token 数",bio),
        (b,"SAR3 -> SAR3+years","传记","年份数量和年份分歧",bio),
        (extra,"SAR -> S_all","传记","长度与两项年份特征",strong)]
    ax = fig.add_axes([.367,.159,.385,.248])
    ax.set(xlim=(-.02,.08),ylim=(-.5,4.5),yticks=[])
    ticks = np.arange(-.02,.081,.02)
    ax.set_xticks(ticks,labels=[f"{v:.2f}" for v in ticks])
    ax.tick_params(axis="x",colors=gray,labelsize=9,length=0,pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for x in ticks:
        ax.axvline(x,color=gray if abs(x)<1e-6 else rule,lw=1)
    for i,(r,k,group,t,c) in enumerate(entries):
        v = r["paired"][k]
        lo,hi = v["ci95"]
        diff = v["reduction"]
        y = .159 + (4.5-i)*.248/5
        label(.045,y,group,10,c,True)
        label(.127,y,t,11)
        ax.plot([lo,hi],[4-i]*2,color=c,lw=2)
        ax.plot(diff,4-i,"o",markersize=7,color=c,markeredgecolor="white")
        label(.773,y,f"{diff:+.4f}",10,c,True)
        label(.842,y,f"[{lo:+.3f}, {hi:+.3f}]",9,gray)
    divider(.094)
    label(.045,.059,"横线表示 95% 配对区间。上图反映实际预测能力，理论下界另见报告。传记采用分段 SAR 和自动判分。",10,gray)
    fig.savefig(root/"information_comparison.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
