"""Render plots from saved evidence without recomputing model predictions."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve

from .optimization import REPORT, OPT, NAMES, FILES, read_split, TARGET
from .validation import RF1, RR
from .decisions import R
from .baselines import REPAIR
from .inference import FINAL

CHARTS = REPORT/"figures/optimization"
END = REPORT/"figures/final_evaluation"
sns.set_theme(style="whitegrid",font_scale=.94)
NAVY,TEAL,ORANGE = "#40577B","#00796E","#B4521D"


def save(fig,file):
    fig.savefig(file,dpi=155,bbox_inches="tight")
    plt.close(fig)


def confusion(name,cm,title,path):
    cm = np.asarray(cm)
    rate = cm/cm.sum(axis=1,keepdims=True)
    annotations = [[f"{n:,}\n{r:.1%}" for n,r in zip(row,p)] for row,p in zip(cm,rate)]
    labels = ["Functional","Needs repair","Non-functional"]
    fig,ax = plt.subplots(figsize=(7.5,4.5),layout="constrained")
    sns.heatmap(rate,annot=annotations,fmt="",cmap="Blues",vmin=0,vmax=1,
                xticklabels=labels,yticklabels=labels,cbar_kws={"label":"Share of actual class"},
                linewidths=2,ax=ax)
    ax.set(xlabel="Predicted condition",ylabel="Actual condition")
    ax.tick_params(axis="y",rotation=0)
    ax.set_title(f"{name} · {title}",weight="bold",pad=14)
    save(fig,path)


def bars(frame,title,path):
    fig,ax = plt.subplots(figsize=(8,4.5),layout="constrained")
    frame.iloc[::-1].plot.barh(ax=ax,width=.74,color=[NAVY,TEAL])
    for bars_ in ax.containers:
        ax.bar_label(bars_,fmt="%.3f",padding=3,fontsize=9)
    ax.set(xlim=(0,1),xlabel="Validation score",ylabel="")
    ax.set_title(title,weight="bold",loc="left",pad=10)
    ax.legend(loc="lower right",frameon=False)
    ax.grid(axis="y",visible=False)
    sns.despine(left=True,bottom=True)
    save(fig,path)


def comparisons():
    CHARTS.mkdir(parents=True,exist_ok=True)
    base = pd.read_csv(REPORT/"model_metrics.csv",index_col="model")
    optimized = pd.read_csv(REPORT/"optimization_metrics.csv",index_col="model")
    for key,title,file in [("macro_f1","Macro F1","macro_f1"),("accuracy","Accuracy","accuracy"),
                           (RF1,"Repair F1","repair_f1"),(RR,"Repair recall","repair_recall")]:
        bars(pd.DataFrame({"Baseline":base[key],"Optimized":optimized[key]}),title,CHARTS/(file+".png"))
    matrices = json.loads((OPT/"confusion.json").read_text())
    for n in NAMES:
        confusion(n,matrices[n],"Validation",CHARTS/("cm_"+FILES[n].split(".")[0]+".png"))
    pair = pd.read_csv(REPORT/"xgboost_pair.csv",index_col="representation")
    compare = pair[["accuracy","macro_f1","balanced_accuracy",REPAIR+"_precision",RR,RF1]].T
    compare.index = ["Accuracy","Macro F1","Balanced accuracy","Repair precision","Repair recall","Repair F1"]
    bars(compare,"XGBoost · Matched input comparison",CHARTS/"sparse_dense.png")
    y = read_split("validation")[TARGET].eq(REPAIR)
    trials = pd.read_csv(REPORT/"thresholds.csv")
    for mode in ("calibration","thresholds"):
        fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained",sharex=True,sharey=True)
        for ax,n in zip(axes.flat,NAMES):
            if mode=="calibration":
                p = np.load(OPT/(n+"_validation.npz"))
                ax.plot([0,1],[0,1],"--",color="gray",label="Ideal")
                for k,c in [("original",NAVY),("trial",TEAL)]:
                    observed,pred = calibration_curve(y,p[k][:,R],n_bins=8,strategy="uniform")
                    ax.plot(pred,observed,"o-",ms=4,color=c,label=k.title())
                ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02))
            else:
                tab = trials.loc[trials.model==n]
                for key,label,c in [("macro_f1","Macro F1",NAVY),(RF1,"Repair F1",TEAL),(RR,"Repair recall",ORANGE)]:
                    ax.plot(tab.threshold.iloc[1:].astype(float),tab[key].iloc[1:],"o-",ms=3,color=c,label=label)
                    ax.axhline(tab[key].iloc[0],color=c,ls=":",lw=1.2)
                ax.set(ylim=(0,1))
            ax.set_title(n,weight="bold",fontsize=11)
        last = axes.flat[-1]
        last.axis("off")
        last.legend(*axes.flat[0].get_legend_handles_labels(),loc="center",frameon=False)
        if mode=="calibration":
            fig.suptitle("Repair probability reliability · Validation",weight="bold")
            fig.supxlabel("Mean predicted probability in bin")
            fig.supylabel("Observed repair fraction")
        else:
            fig.suptitle("Repair thresholds · Dotted lines show default decisions",weight="bold")
            fig.supxlabel("Minimum repair probability")
            fig.supylabel("Validation score")
        save(fig,CHARTS/(mode+".png"))


def final_chart():
    END.mkdir(parents=True,exist_ok=True)
    confusion(json.loads((FINAL/"config.json").read_text())["model"],
              json.loads((FINAL/"evaluation.json").read_text())["confusion"],
              "Final held-out evaluation",END/"confusion.png")
