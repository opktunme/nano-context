"""Build all article figures with Python and Matplotlib, using the released CSVs."""
import csv
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
INK, GRAY, RULE = "#142B3E", "#475D71", "#DCE5EA"
TEAL, BLUE, OCHRE, RED = "#00766F", "#3A60AF", "#B8681C", "#B44C36"
ARMS = ["stock", "direct", "matched", "equal"]
LABEL = ["Stock", "Direct", "Matched FP8", "Equal FP8"]
COL = [GRAY, TEAL, OCHRE, BLUE]
NAMES = ["BABILong", "MRCR · 8 needles", "LongBench v2", "LongMemEval M*"]
BENCH = ["ba", "mr", "lb", "lm"]
BINS = ["131072","262144","524288","1000000"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,
    "text.color":INK,"axes.labelcolor":GRAY,"axes.titlecolor":INK,
    "axes.spines.top":False, "axes.spines.right":False,"axes.spines.left":False,
    "axes.spines.bottom":False,"xtick.color":GRAY,"ytick.color":GRAY,
    "xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True,"axes.titleweight":"bold"})

def read(name):
    with (ROOT / name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def out(fig,name):
    fig.savefig(ROOT / "paper" / (name+".pdf"), metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(OUT / (name+".png"), dpi=184)
    plt.close(fig)

def grid(ax):
    ax.grid(axis="x", color=RULE, linewidth=.75)
    ax.tick_params(axis="both",labelsize=9.8,pad=5)

def key(f,y=.99):
    f.legend(handles=[Patch(color=c,label=t) for c,t in zip(COL,LABEL)],loc="upper center",
             bbox_to_anchor=(.5,y),ncol=4,frameon=False,fontsize=10.5,handlelength=1.1,columnspacing=1.65)

def med(rows,key):
    return median(float(r[key]) for r in rows)

score = read("study/score_summary.csv")
pairs = read("study/score_pairs.csv")
memory = read("study/memory.csv")
def subset(arm,b):
    return [v for v in memory if v["arm"]==arm and v["bin"]==b]
def quality():
    data = {(r["suite"],r["arm"]):r for r in score if r["bin"]=="all"}
    fig,axs = plt.subplots(2,2, figsize=(9.0,5.0))
    fig.subplots_adjust(left=.152, right=.97, top=.898,bottom=.13,wspace=.6,hspace=.60)
    for ax,s,name in zip(axs.flat,BENCH,NAMES):
        vals=[float(data[s,a]["score_pct"]) for a in ARMS]
        ax.barh(range(4),vals,height=.59,color=COL)
        ax.set_yticks(range(4),LABEL)
        ax.set_ylim(3.6,-.6)
        ax.set_xlim(0,103)
        ax.set_xticks([0,25,50,75,100])
        grid(ax)
        ax.text(-.404,1.08,name,transform=ax.transAxes,fontsize=12,weight="bold")
        ax.text(.99,1.08,"n = "+data[s,"stock"]["n"],ha="right",transform=ax.transAxes,fontsize=9.6,color=GRAY)
        for i,v in enumerate(vals):
            ax.text(v+1.9,i,f"{v:.2f}",va="center",fontsize=9.5,color=INK,weight="bold" if i==1 else "normal")
    fig.text(.013,.022,"MRCR uses mean similarity × 100. Other scores are accuracy (%).    * Adapted histories and a Nano judge.",size=9.6,color=GRAY)
    out(fig,"benchmarks")

def capacity():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9,3.65),gridspec_kw={"width_ratios":[1.15,1]})
    fig.subplots_adjust(left=.085,right=.97,top=.75,bottom=.135,wspace=.36)
    key(fig,1.015)
    for a,c,fmt in zip(ARMS,COL,["o-","o-","^--","s:"]):
        y=[med(subset(a,b),"end_bytes")/1e6 for b in BINS]
        ax.plot(range(4),y,fmt,lw=1.9,ms=6.2,color=c,mfc="white" if a=="equal" else c,mew=1.25)
    ax.set_yscale("log")
    ax.set_yticks([80,160,320,640,1280,2560,5120],["80","160","320","640","1,280","2,560","5,120"])
    ax.minorticks_off()
    ax.set_ylim(65,6600)
    ax.grid(axis="y",color=RULE,lw=.8)
    ax.set_title("Median end state (MB, log scale)",loc="left",fontsize=11.1,pad=12)
    ax.set_xticks(range(4),["128K","256K","512K","1M"])
    ax.tick_params(axis="both",labelsize=9.3,pad=5)
    ax.set_xlim(-.17,3.18)
    bx.set_title("Direct reaching 10× at both endpoints",loc="left",fontsize=10.6,pad=12)
    for i,b in enumerate(BINS):
        r=subset("direct",b)
        n=len(r)
        k=sum(int(v["both_ge10"]) for v in r)
        pct=100*k/n
        bx.barh(i,100,color="#E5EDEF",height=.55)
        bx.barh(i,pct,color=TEAL,height=.55)
        bx.text(3,i,f"{k} / {n}",va="center",color="white",fontsize=9.5,weight="bold")
        bx.text(120,i,f"{pct:.0f}%",ha="right",va="center",fontsize=9.7,weight="bold")
    bx.set_xlim(0,121)
    bx.set_ylim(3.55,-.55)
    bx.set_yticks(range(4),["128K","256K","512K","1M"])
    bx.set_xticks([0,50,100],["0%","50%","100%"])
    bx.tick_params(labelsize=9.4,pad=5)
    out(fig,"memory")

def change():
    d={r["suite"]:r for r in pairs if r["bin"]=="all" and r["arm"]=="direct" and r["reference"]=="stock"}
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9,2.8),gridspec_kw={"width_ratios":[1.32,1]})
    fig.subplots_adjust(left=.204,right=.977,top=.79,bottom=.16,wspace=.31)
    ax.set_title("Direct minus Stock (points)",loc="left",fontsize=11,pad=12)
    bx.set_title("Stock successes kept by Direct",loc="left",fontsize=11,pad=12)
    ax.axvline(0,c=INK,lw=.98)
    for i,s in enumerate(BENCH):
        z=d[s];c=TEAL if float(z["delta_pp"])>0 else RED
        lo,hi,mu=map(float,[z["delta_low_pp"],z["delta_high_pp"],z["delta_pp"]])
        ax.hlines(i,lo,hi,lw=2.6,color=c);ax.plot(mu,i,"o",ms=6.8,color=c,mec="white",mew=1)
        ax.text(hi+2,i,f"{mu:+.1f}",va="center",color=c,weight="bold",size=10)
        kept,total=map(int,[z["ref_kept"],z["ref_correct"]])
        bx.barh(i,100,height=.54,color="#E5EDEF")
        bx.barh(i,kept*100/total,height=.54,color=GRAY)
        bx.text(3.5,i,f"{kept} / {total}",color="white",va="center",size=9.7,weight="bold")
        bx.text(122,i,f"{100*kept/total:.0f}%",ha="right",va="center",size=9.7)
    bx.axvline(95,lw=1.4,ls="--",color=RED)
    ax.set_yticks(range(4),NAMES)
    ax.set_xlim(-22,76)
    ax.set_xticks([-20,0,20,40,60])
    bx.set_yticks([]);bx.set_xlim(0,123)
    bx.set_xticks([0,50,95],["0%","50%","95% target"])
    for p in [ax,bx]:
        p.set_ylim(3.5,-.5);grid(p)
    out(fig,"retention")

def speed():
    f,axs=plt.subplots(1,2,figsize=(9,2.55))
    f.subplots_adjust(left=.213,right=.97,top=.74,bottom=.16,wspace=.18)
    rows=read("desktop/summary.csv")
    for i,(ax,key_,title) in enumerate(zip(axs,["pyro","single"],["Optimized replay · 512K budget","Single-token port · 1M budget"])):
        sample=[r for r in rows if r["test"]==key_ and not r["mode"]=="FP8, slots capped"]
        assert len(sample)==4
        for j,r in enumerate(sample):
            c=[GRAY,"#7CA9A2",TEAL,BLUE][j]
            y=float(r["median_tps"])
            ax.barh(j,y,height=.55,color=c)
            ax.hlines(j,float(r["min_tps"]),float(r["max_tps"]),color=INK,lw=2.4)
            ax.text(y+2.1,j,f"{y:.2f}",va="center",size=9.6,weight="bold")
        ax.set_xlim(0,70);ax.set_ylim(3.5,-.5)
        ax.set_xticks([0,20,40,60]);grid(ax)
        ax.set_yticks(range(4),["Stock","Direct · capped","Direct · more weights","FP8 · more weights"] if not i else [""]*4)
        ax.set_title(title,loc="left",fontsize=10.9,pad=12)
    out(f,"desktop")
if __name__=="__main__":
    quality();capacity();change();speed()
