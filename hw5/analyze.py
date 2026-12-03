"""Derive all report tables/figures from recorded predictions and training logs."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data import BASE, load_data

NAMES = ["logistic", "svm", "mlp", "cnn", "vit"]
LABELS = {"logistic": "Logistic", "svm": "RBF-SVM", "mlp": "MLP", "cnn": "CNN", "vit": "ViT"}
COLORS = ["#718096", "#38a169", "#d69e2e", "#3182ce", "#b83280"]
FIG = BASE / "report/figures"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})


def read(name):
    return json.loads((BASE / "results" / name).read_text())


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs, preds, summary = {}, {}, []
    for name in NAMES:
        stem = name if name in {"logistic", "svm"} else f"{name}_seed42"
        runs[name] = read(stem + ".json")
        archive = np.load(BASE / "results" / f"{stem}_predictions.npz")
        y, preds[name] = archive["y_true"], archive["y_pred"]
        assert len(y) == 10000 and np.array_equal(y, np.load(BASE / "results/logistic_predictions.npz")["y_true"])
        assert accuracy_score(y, preds[name]) == runs[name]["test"]["accuracy"]
        assert np.array_equal(confusion_matrix(y, preds[name]), runs[name]["test"]["confusion_matrix"])
        assert np.isclose(f1_score(y, preds[name], average="macro"), runs[name]["test"]["macro_f1"])
        all_runs = [runs[name]] if name in {"logistic", "svm"} else [read(f"{name}_seed{s}.json") for s in [42,43,44]]
        for r in all_runs:
            assert r["data"] == runs["logistic"]["data"]
            if "history" in r:
                archive = np.load(BASE / "results" / f"{name}_seed{r['seed']}_predictions.npz")
                assert np.array_equal(archive["y_true"], y)
                assert accuracy_score(y, archive["y_pred"]) == r["test"]["accuracy"]
                assert np.isclose(f1_score(y, archive["y_pred"], average="macro"), r["test"]["macro_f1"])
                assert np.array_equal(confusion_matrix(y, archive["y_pred"]), r["test"]["confusion_matrix"])
                assert r["test"]["errors"] == int(np.sum(archive["y_pred"] != y))
                assert len(r["history"]) == r["hyperparameters"]["epochs"]
                best = max(r["history"], key=lambda h: (h["val_accuracy"], -h["val_loss"]))
                assert best["epoch"] == r["best_epoch"]
                assert best["val_accuracy"] == r["val_accuracy"]
        acc = [r["test"]["accuracy"] for r in all_runs]
        summary.append({"model": name, "seed42_accuracy": acc[0], "accuracy_mean": float(np.mean(acc)),
                        "accuracy_std": float(np.std(acc, ddof=1)) if len(acc)>1 else None,
                        "macro_f1": runs[name]["test"]["macro_f1"], "runs": len(acc),
                        "errors": runs[name]["test"]["errors"], "fit_seconds": runs[name]["fit_seconds"],
                        "checkpoint_bytes": runs[name]["checkpoint_bytes"],
                        "parameter_count": runs[name]["parameter_count"]})
    cpu = read("cpu_inference.json")
    for row in summary:
        row["cpu_inference_seconds"] = cpu[row["model"]]["median_seconds"]
    (BASE / "results/summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Four exploratory paired tests, family-wise error controlled by Holm adjustment.
    pairwise = []
    for name in ["logistic", "svm", "mlp", "vit"]:
        cnn_only = int(np.sum((preds["cnn"] == y) & (preds[name] != y)))
        other_only = int(np.sum((preds["cnn"] != y) & (preds[name] == y)))
        p = float(binomtest(cnn_only, cnn_only+other_only, 0.5).pvalue) if cnn_only+other_only else 1.0
        pairwise.append({"comparison": f"cnn_vs_{name}", "cnn_only_correct": cnn_only,
                         "other_only_correct": other_only, "mcnemar_exact_p": p})
    ordered = sorted(pairwise, key=lambda r:r["mcnemar_exact_p"])
    previous = 0.0
    for i, r in enumerate(ordered):
        previous = max(previous, min(1.0, (len(ordered)-i)*r["mcnemar_exact_p"]))
        r["holm_p"] = previous
    (BASE / "results/paired_tests.json").write_text(json.dumps(pairwise, indent=2)+"\n")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    xx = np.arange(5)
    axes[0].bar(xx, [s["seed42_accuracy"]*100 for s in summary], color=COLORS)
    axes[0].set(xticks=xx, xticklabels=[LABELS[n] for n in NAMES], ylim=(90,100), ylabel="Test accuracy (%)")
    for i,r in enumerate(summary):
        axes[0].text(i, r["seed42_accuracy"]*100+0.15, f'{r["seed42_accuracy"]*100:.2f}', ha="center", fontsize=9)
    axes[1].bar(xx, [s["errors"] for s in summary], color=COLORS)
    axes[1].set(xticks=xx, xticklabels=[LABELS[n] for n in NAMES], ylabel="Errors / 10,000 test images")
    for i,r in enumerate(summary):
        axes[1].text(i, r["errors"]+8, str(r["errors"]), ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, "comparison")

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), sharex=True)
    for col,name in enumerate(["mlp","cnn","vit"]):
        h = runs[name]["history"]
        ep = [r["epoch"] for r in h]
        axes[0,col].plot(ep,[r["train_loss"] for r in h],label="Train (dropout on)")
        axes[0,col].plot(ep,[r["val_loss"] for r in h],label="Validation")
        axes[1,col].plot(ep,[100*r["train_accuracy"] for r in h])
        axes[1,col].plot(ep,[100*r["val_accuracy"] for r in h])
        for ax in axes[:,col]:
            ax.axvline(runs[name]["best_epoch"],ls=":",color="gray")
        axes[0,col].set(title=LABELS[name],ylabel="Cross-entropy")
        axes[1,col].set(xlabel="Epoch",ylabel="Accuracy (%)")
    axes[0,0].legend(fontsize=8)
    fig.tight_layout()
    save(fig,"learning_curves")

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4))
    for ax,name in zip(axes.flat,NAMES):
        cm = np.array(runs[name]["test"]["confusion_matrix"])
        norm = cm/cm.sum(1,keepdims=True)
        im=ax.imshow(norm,vmin=0,vmax=1,cmap="Blues")
        ax.set(title=f'{LABELS[name]} ({np.trace(cm):,} correct)',xlabel="Predicted",ylabel="True",
               xticks=range(10),yticks=range(10))
        for i in range(10):
            ax.text(i,i,str(cm[i,i]),ha="center",va="center",fontsize=6,color="white")
    axes[1,2].axis("off")
    fig.tight_layout()
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=0.65,label="Recall fraction",pad=0.02)
    save(fig,"confusion_matrices")

    fig,ax=plt.subplots(figsize=(9,3.3))
    for name,color in zip(NAMES,COLORS):
        cm=np.array(runs[name]["test"]["confusion_matrix"])
        ax.plot(range(10),100*cm.diagonal()/cm.sum(1),"o-",label=LABELS[name],color=color)
    ax.set(xticks=range(10),xlabel="Digit",ylabel="Recall (%)",ylim=(80,100.5))
    ax.legend(ncol=5,fontsize=8,loc="lower left")
    fig.tight_layout()
    save(fig,"class_recall")

    data,_=load_data()
    images=data[-2]
    fig,axes=plt.subplots(5,8,figsize=(9,6.4))
    for row,name in enumerate(NAMES):
        wrong=np.flatnonzero(preds[name]!=y)[:8]
        for col,idx in enumerate(wrong):
            axes[row,col].imshow(images[idx,0],cmap="gray")
            axes[row,col].set_title(f"{y[idx]} -> {preds[name][idx]}",fontsize=8)
            axes[row,col].set(xticks=[],yticks=[])
            for spine in axes[row,col].spines.values():
                spine.set_visible(False)
        axes[row,0].set_ylabel(LABELS[name],fontsize=9)
    fig.tight_layout()
    save(fig,"error_examples")

    fig,axes=plt.subplots(1,2,figsize=(10,3.3))
    for ax,key,title in [(axes[0],"fit_seconds","Recorded training procedure (s; CPU / GPU)"),
                         (axes[1],"cpu_inference_seconds","CPU inference, 10,000 images (s)")]:
        values=[s[key] for s in summary]
        ax.bar(xx,values,color=COLORS)
        ax.set(xticks=xx,xticklabels=[LABELS[n] for n in NAMES],ylabel=title,yscale="log")
        for i,v in enumerate(values):
            ax.text(i,v*1.12,f"{v:.2f}",ha="center",fontsize=8)
        ax.set_ylim(top=max(values)*2.5)
    fig.tight_layout()
    save(fig,"cost")

    # Tables inserted by LaTeX; their numbers cannot drift from the result JSONs.
    lines=[]
    for s in summary:
        name=s["model"]
        lines.append(f"{LABELS[name]} & {100*s['seed42_accuracy']:.2f} & {s['macro_f1']:.4f} & "
                     f"{s['errors']} & {100*runs[name]['val_accuracy']:.2f} \\\\")
    (BASE / "report/results_rows.tex").write_text("\\newcommand{\\ResultsRows}{%\n"+"\n".join(lines)+"\n}\n")
    lines=[]
    for s in summary:
        params=str(s["parameter_count"]) if s["parameter_count"] is not None else f"{runs['svm']['support_vectors']} SV"
        lines.append(f"{LABELS[s['model']]} & {params} & {s['checkpoint_bytes']/2**20:.3f} & "
                     f"{s['fit_seconds']:.2f} & {s['cpu_inference_seconds']:.3f} \\\\")
    (BASE / "report/cost_rows.tex").write_text("\\newcommand{\\CostRows}{%\n"+"\n".join(lines)+"\n}\n")
    lines=[]
    for name in ["mlp","cnn","vit"]:
        rr=[read(f"{name}_seed{s}.json") for s in [42,43,44]]
        acc=[100*r["test"]["accuracy"] for r in rr]
        epochs="/".join(str(r["best_epoch"]) for r in rr)
        lines.append(f"{LABELS[name]} & "+" & ".join(f"{a:.2f}" for a in acc)+
                     f" & {np.mean(acc):.2f} $\\pm$ {np.std(acc,ddof=1):.2f} & {epochs} \\\\")
    (BASE / "report/seeds_rows.tex").write_text("\\newcommand{\\SeedsRows}{%\n"+"\n".join(lines)+"\n}\n")
    lines=[]
    for r in pairwise:
        label=LABELS[r["comparison"].removeprefix("cnn_vs_")]
        lines.append(f"CNN vs. {label} & {r['cnn_only_correct']} & {r['other_only_correct']} & {r['holm_p']:.2e} \\\\")
    (BASE / "report/paired_rows.tex").write_text("\\newcommand{\\PairedRows}{%\n"+"\n".join(lines)+"\n}\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
