"""Draw Phase 6 charts from the exported validation tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .reliability_analysis import REPORT, LABELS

OUT = REPORT/"figures/reliability"
COLORS = ["#006a73", "#b24823", "#524992"]
SHORT = ["Functional", "Needs repair", "Non functional"]


def save(fig, name, title, note):
    fig.suptitle(title, weight="bold", fontsize=15)
    fig.text(.5, .025, note, ha="center", fontsize=9, color="#394754")
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=(0,.07,1,.97))
    fig.savefig(OUT/(name+".png"), dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(REPORT/"reliability_predictions.csv")
    bins = pd.read_csv(REPORT/"reliability_bins.csv")
    metrics = pd.read_csv(REPORT/"calibration_metrics.csv")
    for overall in [True, False]:
        labels = ["top"] if overall else LABELS
        fig, axes = plt.subplots(1, len(labels), figsize=(7 if overall else 12,5), squeeze=False)
        for j, (ax, key) in enumerate(zip(axes[0], labels)):
            g = bins[bins.series == key]
            ax.plot([0,1],[0,1],"--",color="gray",label="Ideal")
            ax.plot(g.score,g.observed,color=COLORS[j],lw=1)
            ax.scatter(g.score,g.observed,s=15+g.n*.027,color=COLORS[j])
            ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",
                   ylabel="Observed frequency", title="Argmax correctness" if overall else SHORT[j])
            ax.legend()
        save(fig, "01_overall" if overall else "02_classes",
             "Top-label reliability" if overall else "One-vs-rest reliability",
             "Validation  /  Larger points indicate more records. Below the diagonal means overprediction.")

    fig, ax = plt.subplots(figsize=(8,5))
    for i, row in metrics.iterrows():
        ax.bar(np.arange(3)+(i-.5)*.35, [row["brier_"+k] for k in LABELS], width=.35,
               label=row.variant, color=COLORS[i])
    ax.set(xticks=range(3), xticklabels=SHORT, ylabel="Mean squared probability error")
    ax.legend()
    save(fig,"03_brier","Class-wise Brier scores","Lower is better within a class. Class frequencies affect the scale.")

    for i, (key, title) in enumerate([("confidence","Maximum probability"),("entropy","Entropy (nats)"),
                                       ("margin","Top-two margin")],4):
        fig, ax = plt.subplots(figsize=(8,5))
        ax.hist([d.loc[d.error==v,key] for v in [False,True]], bins=30, stacked=True,
                label=["Correct","Incorrect"],color=COLORS[:2])
        ax.legend()
        ax.set(xlabel=title,ylabel="Validation records")
        save(fig,f"{i:02}_{key}",title+" by frozen decision outcome",
             "Bar height counts all records in the interval. Orange counts errors.")

    a = pd.read_csv(REPORT/"abstention_analysis.csv")
    for i, (key,title) in enumerate([("risk","Error rate"),("accuracy","Accuracy"),
                                     ("macro_f1","Macro F1")],7):
        fig, ax = plt.subplots(figsize=(8,5))
        for (name,g),color,style in zip(a.groupby("signal"),COLORS,["-","--",":"]):
            ax.plot(g.coverage,g[key],style,label=name.capitalize(),color=color,lw=2)
        ax.set(xlabel="Accepted fraction of validation",ylabel=title,xlim=(0,1),ylim=(0,1.02))
        ax.legend()
        save(fig,f"{i:02}_{key}",title+" among accepted predictions",
             "Each line varies one cutoff. Small accepted sets can produce unstable estimates.")

    fig, ax = plt.subplots(figsize=(8,5))
    counts = d.ood_score.value_counts().sort_index()
    ax.bar_label(ax.bar(counts.index, counts, color=COLORS[0]))
    ax.set(xlabel="Triggered checks per row",ylabel="Validation records")
    save(fig,"10_ood","Input review counts","One or more triggers flags the row. Counts do not measure severity.")
    fig, ax = plt.subplots(figsize=(8,6))
    t = pd.read_csv(REPORT/"ood_triggers.csv").iloc[::-1]
    ax.bar_label(ax.barh(t.trigger,t.records,color=COLORS[0]),padding=3)
    ax.set(xlabel="Validation records",xlim=(0,t.records.max()*1.13))
    save(fig,"11_triggers","Frequent input warnings","One record can trigger several checks.")
    fig, ax = plt.subplots(figsize=(7,5))
    g = d.groupby("ood_flag").error.agg(["mean","size"])
    ax.bar_label(ax.bar(["Unflagged","Flagged"],g["mean"],color=COLORS[:2]),
                 labels=[f"{v:.2%}  (n={n:,})" for v,n in zip(g["mean"],g["size"])])
    ax.set(ylabel="Fraction of decisions incorrect",ylim=(0,.4))
    save(fig,"12_errors","Validation errors by input flag","Observed association only. Flagged rows may still be correct.")


if __name__ == "__main__":
    main()
