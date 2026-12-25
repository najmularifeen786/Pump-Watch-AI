"""Render Phase 5 figures from verified model outputs and measured contributions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from .explain import FIGURES, LABELS, REPAIR, importance, local_table
from .shap_analysis import load_evidence

KEYS = ["functional","repair","non_functional"]
COLORS = ["#007971","#ad520f","#9e365f"]
NUMERIC = ["pump_age","population","gps_height","amount_tsh","recorded_year","longitude","latitude"]
AXIS = {"population":"log(1 + population)", "amount_tsh":"log(1 + amount_tsh)",
        "pump_age":"Pump age in years (includes median fills)", "recorded_year":"Survey year",
        "gps_height":"GPS height","longitude":"Longitude (includes median fills)",
        "latitude":"Latitude (includes median fills)"}


def save(fig,stem):
    fig.savefig(FIGURES/(stem+".png"),dpi=145,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def bar(frame,field,stem,title,color):
    vals = frame.nlargest(20,field)[field].sort_values()
    fig,ax = plt.subplots(figsize=(10,6.9), layout="constrained")
    bars = ax.barh(vals.index,vals,color=color,height=.72)
    ax.bar_label(bars,fmt="%.4f",padding=4,fontsize=9)
    ax.set_xlim(0,vals.max()*1.23)
    ax.set_xlabel("Mean absolute SHAP contribution (raw margin)" if stem.startswith("transformed")
                  else "Sum of mean absolute SHAP contributions (raw margin)")
    ax.set_title(title,loc="left",weight="bold",pad=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=9)
    ax.grid(axis="x",alpha=.2)
    save(fig,stem)


def render():
    FIGURES.mkdir(exist_ok=True,parents=True)
    bundle,train,valid,x,pred,mapping,a = load_evidence()
    phi,base = a["values"],a["base"]
    table,groups = importance(phi,mapping)
    names = mapping.feature.tolist()
    # The dense display array represents absent indicators as 0 for the reader only.
    values = x.toarray()
    short = [s.split("__",1)[1] for s in names]
    for stem,frame,title in [("transformed",table.set_index("feature"),"Transformed features"),
                             ("grouped",groups,"Logical predictors")]:
        for label,k,c in zip(["overall",*LABELS],["overall",*KEYS],["#315883",*COLORS]):
            bar(frame,label,stem+"_"+k,f"{title} · {label} · top 20",c)
    np.random.seed(42)
    for i,label in enumerate(LABELS):
        exp = shap.Explanation(values=phi[:,:,i],data=values,feature_names=short,
                               base_values=np.repeat(base[i],len(valid)))
        ax = shap.plots.beeswarm(exp,max_display=15,show=False,plot_size=(10,6.7),
                                 group_remaining_features=False,color_bar_label="Transformed value")
        ax.set_title(f"Validation · {label}",weight="bold",loc="left",pad=12)
        ax.set_xlabel("SHAP contribution to class margin")
        save(ax.figure,"summary_"+KEYS[i])
    for field in NUMERIC:
        j = mapping.index[mapping.predictor.eq(field)].item()
        fig,axes = plt.subplots(1,3,figsize=(12,3.7),sharey=True,layout="constrained")
        for k,ax in enumerate(axes):
            ax.axhline(0,color="#728195",lw=.9,ls="--")
            ax.scatter(values[:,j],phi[:,j,k],s=13,alpha=.43,c=COLORS[k],linewidths=0)
            ax.set_title(LABELS[k],color=COLORS[k],weight="bold",fontsize=11)
            if field=="recorded_year":
                ax.set_xticks(np.unique(values[:,j]))
                ax.ticklabel_format(useOffset=False,axis="x")
            ax.spines[["right","top"]].set_visible(False)
        axes[0].set_ylabel("SHAP contribution to margin")
        fig.supxlabel(AXIS[field],fontsize=11)
        fig.suptitle("Dependence · "+names[j],weight="bold")
        save(fig,"dependence_"+field)
    for case in local_table(valid,pred,phi,mapping).itertuples():
        for k in dict.fromkeys([LABELS.index(case.prediction),REPAIR]):
            exp = shap.Explanation(values=phi[case.row,:,k],base_values=base[k],
                                   data=values[case.row],feature_names=short)
            shap.plots.waterfall(exp,max_display=11,show=False)
            fig = plt.gcf()
            fig.suptitle(f"Waterpoint {case.id} · {LABELS[k]} margin",y=1.075,weight="bold")
            fig.axes[0].set_xlabel("Raw class margin",labelpad=30)
            save(fig,"waterfall_"+case.id+"_"+KEYS[k])


if __name__=="__main__":
    render()
