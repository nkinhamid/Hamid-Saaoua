"""
Run all Phase 2 experiments on the FULL dataset.  

"""

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from student_project.phase2 import (
    GBModel, LRModel, RFModel, Stacking, WithSelection, default_base_models,
    load_full, metrics, run_online_simulation, select_k_best,
)

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
X, y = load_full()
Xv, yv = X.values, y.values
cols = list(X.columns)
summary = {"n_rows": int(len(X)), "n_features": int(X.shape[1]), "at_risk_rate": float(yv.mean())}

# colour-blind-safe colours + different markers so colour is never the only cue
BLUE, ORANGE, GREEN, GREY, PINK = "#0072B2", "#D55E00", "#009E73", "#6b6b6b", "#CC79A7"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})

# ------------------------------------------------------------------
# Baseline: single 70/30 split (same split as the Phase 1 tests)
# ------------------------------------------------------------------
Xtr, Xte, ytr, yte = train_test_split(Xv, yv, test_size=0.3, random_state=42, stratify=yv)
split = {}
for name, mk in {"RF (scratch)": RFModel, "Gradient Boosting": GBModel}.items():
    split[name] = metrics(yte, mk().fit(Xtr, ytr).predict_proba(Xte))
summary["split_baseline"] = split

# ------------------------------------------------------------------
# Repeated 5-fold CV (5 repeats = 25 folds). Every selector / meta model is fit
# on the training fold only.
# ------------------------------------------------------------------
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
folds = list(rskf.split(Xv, yv))
KS = [5, 10, 15, 20, None]
res = {}  # name -> list of (f1, auc) per fold
for tr, te in folds:
    for model_name, mk in {"RF": RFModel, "GB": GBModel}.items():
        for k in KS:
            label = f"{model_name} k={k if k else 'all'}"
            res.setdefault(label, []).append(metrics(yv[te], WithSelection(mk(), k).fit(Xv[tr], yv[tr]).predict_proba(Xv[te])))
    res.setdefault("LR k=all", []).append(metrics(yv[te], LRModel().fit(Xv[tr], yv[tr]).predict_proba(Xv[te])))
    st = Stacking(default_base_models).fit(Xv[tr], yv[tr])  # balanced meta learner
    res.setdefault("Stacking (balanced meta)", []).append(metrics(yv[te], st.predict_proba(Xv[te])))
    res.setdefault("Simple average", []).append(metrics(yv[te], st.base_proba(Xv[te]).mean(axis=1)))
    st2 = Stacking(default_base_models, meta=LogisticRegression(max_iter=1000)).fit(Xv[tr], yv[tr])
    res.setdefault("Stacking (plain meta)", []).append(metrics(yv[te], st2.predict_proba(Xv[te])))

table = pd.DataFrame(
    {k: {"F1": np.mean([m[0] for m in v]), "F1_sd": np.std([m[0] for m in v]),
         "AUC": np.mean([m[1] for m in v]), "AUC_sd": np.std([m[1] for m in v])} for k, v in res.items()}
).T.round(3)
table.to_csv(OUT / "cv_results.csv")
print(table)


def paired(a, b):
    """mean difference (a-b) in F1 and AUC, share of folds where a>b (F1), and std error."""
    A, B = np.array(res[a]), np.array(res[b])
    d = A - B
    return {"dF1": float(d[:, 0].mean()), "dF1_se": float(d[:, 0].std(ddof=1) / np.sqrt(len(d))),
            "dAUC": float(d[:, 1].mean()), "dAUC_se": float(d[:, 1].std(ddof=1) / np.sqrt(len(d))),
            "win_F1": float((d[:, 0] > 0).mean())}


summary["fs_paired"] = {f"{m} k={k} vs all": paired(f"{m} k={k}", f"{m} k=all") for m in ["RF", "GB"] for k in [5, 10, 15, 20]}
summary["stack_paired"] = {
    "Stack vs GB": paired("Stacking (balanced meta)", "GB k=all"),
    "Stack vs RF": paired("Stacking (balanced meta)", "RF k=all"),
    "Stack vs LR": paired("Stacking (balanced meta)", "LR k=all"),
    "Stack vs average": paired("Stacking (balanced meta)", "Simple average"),
}

# most informative features on the full data (description only)
mi_idx = select_k_best(Xv, yv, 10)
summary["top10_features"] = [cols[i] for i in mi_idx]

# ---- Figure 1: feature selection ----
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
xs = ["5", "10", "15", "20", "all"]
for m, c, mk in [("RF", BLUE, "o"), ("GB", ORANGE, "s")]:
    for j, metric in enumerate(["F1", "AUC"]):
        vals = [table.loc[f"{m} k={k if k else 'all'}", metric] for k in KS]
        ax[j].plot(xs, vals, color=c, marker=mk, lw=2, ms=6)
        ax[j].text(4.08, vals[-1], "RF (scratch)" if m == "RF" else "GB", color="#333", va="center", fontsize=9)
for j, metric in enumerate(["F1", "AUC"]):
    ax[j].set_title(f"{metric} vs number of features kept", fontsize=10, loc="left")
    ax[j].set_xlabel("features kept (k)"); ax[j].set_xlim(-0.2, 5.3)
plt.tight_layout(); plt.savefig(OUT / "fig_feature_selection.png"); plt.close()

# ---- Figure 2: stacking ----
names = ["RF k=all", "GB k=all", "LR k=all", "Simple average", "Stacking (balanced meta)"]
labels = ["RF\n(scratch)", "GB", "Logistic\nReg.", "Simple\naverage", "Stacking"]
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
for j, metric in enumerate(["F1", "AUC"]):
    v = [table.loc[n, metric] for n in names]
    bars = ax[j].bar(labels, v, color=[GREY, GREY, GREY, GREY, BLUE], width=0.6)
    for b, val in zip(bars, v):
        ax[j].text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.2f}", ha="center", fontsize=8)
    ax[j].set_title(f"{metric} (25-fold CV mean)", fontsize=10, loc="left"); ax[j].tick_params(axis="x", labelsize=8)
    ax[j].set_ylim(0.25 if metric == "F1" else 0.6, max(v) + 0.06)
plt.tight_layout(); plt.savefig(OUT / "fig_stacking.png"); plt.close()

# ------------------------------------------------------------------
# Online learning simulation: 20 random orderings of the data
# ------------------------------------------------------------------
runs = [r for r in (run_online_simulation(X, y, s) for s in range(20)) if r]
steps = len(runs[0])
n_seen = [runs[0][i]["n_seen"] for i in range(steps)]
curves = {}
for key in ["static", "sgd", "retrain", "wm"]:
    A = np.array([[r[key] for r in run] for run in runs])
    curves[key] = {"F1": A[:, :, 0].mean(0), "AUC": A[:, :, 1].mean(0), "AUC_se": A[:, :, 1].std(0, ddof=1) / np.sqrt(len(runs)),
                   "F1_se": A[:, :, 0].std(0, ddof=1) / np.sqrt(len(runs))}
pd.DataFrame({f"{k}_{m}": curves[k][m] for k in curves for m in ["F1", "AUC"]}, index=n_seen).round(3).to_csv(OUT / "online_curves.csv")

# prequential error on the stream (predict first, then learn)
preq = {}
for key in ["static", "sgd", "wm"]:
    wrong = sum(r["mistakes"][key] for run in runs for r in run[1:])
    total = sum(r["mistakes"]["n"] for run in runs for r in run[1:])
    preq[key] = wrong / total
summary["online"] = {
    "n_runs": len(runs), "n_seen": n_seen,
    "final": {k: {"F1": float(curves[k]["F1"][-1]), "AUC": float(curves[k]["AUC"][-1])} for k in curves},
    "start": {k: {"F1": float(curves[k]["F1"][0]), "AUC": float(curves[k]["AUC"][0])} for k in curves},
    "prequential_error": preq,
}
# paired final comparison WM vs static (AUC / F1 on the same test sets)
fin = {k: np.array([run[-1][k] for run in runs]) for k in ["static", "sgd", "retrain", "wm"]}
for k in ["wm", "sgd", "retrain"]:
    d = fin[k] - fin["static"]
    summary["online"][f"{k}_minus_static_final"] = {
        "dF1": float(d[:, 0].mean()), "dF1_se": float(d[:, 0].std(ddof=1) / np.sqrt(len(d))),
        "dAUC": float(d[:, 1].mean()), "dAUC_se": float(d[:, 1].std(ddof=1) / np.sqrt(len(d))),
        "win_AUC": float((d[:, 1] > 0).mean())}

fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
style = {"static": (GREY, "--", "x", "Static GB"), "sgd": (GREEN, "-", "^", "SGD (online)"),
         "wm": (BLUE, "-", "o", "Weighted majority"), "retrain": (ORANGE, "-", "s", "Retrain on all")}
for j, metric in enumerate(["F1", "AUC"]):
    for key, (c, ls, mk, lab) in style.items():
        ax[j].plot(n_seen, curves[key][metric], color=c, ls=ls, marker=mk, ms=4, lw=1.8, label=lab)
    ax[j].set_title(f"Test {metric} as new students arrive", fontsize=10, loc="left")
    ax[j].set_xlabel("students seen so far")
ax[1].legend(fontsize=7.5, frameon=False, loc="lower right")
plt.tight_layout(); plt.savefig(OUT / "fig_online.png"); plt.close()

json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
