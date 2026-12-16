"""
Phase 2

  1. Feature selection: mutual-information filter, fit inside each fold
  2. Stacking: RF (scratch) + GB + Logistic Regression -> meta learner
  3. Online learning: base data + data arriving in batches, weighted-majority ensemble
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .student_project import (
    RandomForest, load_data, preprocess_data, train_gb_pipeline, ROOT,
)

FULL_PATH = ROOT / "datasets" / "student-mat.csv"


def load_full():
    """Full dataset -> (X DataFrame in [0,1], y Series of at_risk)."""
    df = load_data(FULL_PATH)
    assert len(df) == 395, "Phase 2 must use the full dataset"
    proc = preprocess_data(df)
    return proc.drop(columns=["at_risk"]), proc["at_risk"]


# ---------------------------------------------------------------
# Model wrappers with one interface: fit(X, y) / predict_proba(X)
# X and y are numpy arrays.
# ---------------------------------------------------------------
class RFModel:
    def __init__(self, n_estimators=50, max_depth=6, seed=42):
        self.rf = RandomForest(n_estimators=n_estimators, max_depth=max_depth, random_state=seed)

    def fit(self, X, y):
        self.rf.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.rf.predict_proba(X)


class GBModel:
    def fit(self, X, y):
        self.m = train_gb_pipeline(pd.DataFrame(X), pd.Series(y))
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(pd.DataFrame(X))[:, 1]


class LRModel:
    def __init__(self, C=0.5):
        self.m = LogisticRegression(C=C, max_iter=2000)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


def metrics(y_true, proba, threshold=0.5):
    pred = (np.asarray(proba) >= threshold).astype(int)
    f1 = f1_score(y_true, pred, zero_division=0)
    auc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan
    return f1, auc


# ---------------------------------------------------------------
# 1. Feature selection
# ---------------------------------------------------------------
def select_k_best(X, y, k, seed=42):
    """Indices of the k columns with the highest mutual information with y."""
    X = np.asarray(X)
    if k is None or k >= X.shape[1]:
        return np.arange(X.shape[1])
    # every column is discrete (counts / ordinal / 0-1 dummies): use integer codes
    codes = np.column_stack([np.unique(X[:, j], return_inverse=True)[1] for j in range(X.shape[1])])
    mi = mutual_info_classif(codes, y, discrete_features=True, random_state=seed)
    return np.sort(np.argsort(mi)[::-1][:k])


class WithSelection:
    """Wrap any model: choose k features on the training data, then fit."""

    def __init__(self, model, k):
        self.model, self.k = model, k

    def fit(self, X, y):
        self.cols = select_k_best(X, y, self.k)
        self.model.fit(np.asarray(X)[:, self.cols], y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X)[:, self.cols])


# ---------------------------------------------------------------
# 2. Stacking
# ---------------------------------------------------------------
class Stacking:
    """Level-0 models are trained on K-1 folds and predict the held-out fold;
    those out-of-fold probabilities become the inputs of a level-1 (meta) model.
    Afterwards every level-0 model is re-fit on all training data."""

    def __init__(self, make_base_models, meta=None, n_folds=5, seed=42):
        self.make_base_models = make_base_models  # function returning a list of fresh models
        self.meta = meta if meta is not None else LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
        self.n_folds, self.seed = n_folds, seed

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        n_models = len(self.make_base_models())
        Z = np.zeros((len(y), n_models))
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        for tr, va in skf.split(X, y):
            for j, m in enumerate(self.make_base_models()):
                Z[va, j] = m.fit(X[tr], y[tr]).predict_proba(X[va])
        self.meta.fit(Z, y)
        self.base = [m.fit(X, y) for m in self.make_base_models()]
        return self

    def base_proba(self, X):
        return np.column_stack([m.predict_proba(np.asarray(X)) for m in self.base])

    def predict_proba(self, X):
        return self.meta.predict_proba(self.base_proba(X))[:, 1]


def default_base_models():
    return [RFModel(), GBModel(), LRModel()]


# ---------------------------------------------------------------
# 3. Online learning: weighted-majority ensemble
# ---------------------------------------------------------------
POS_COST = 2.0  # a missed at-risk student counts as 2 mistakes (classes are imbalanced)


def run_online_simulation(X, y, seed, n_base=60, batch=24, beta=0.9):
    """Simulate base data + new data arriving over time.

    Returns a list of dicts, one per time step (step 0 = base data only), with
    the test-set F1 / AUC of each learner:
      static   - GB trained once on the base data, never updated
      sgd      - logistic model updated with partial_fit as batches arrive
      retrain  - GB re-fit on everything seen so far (costly reference)
      wm       - weighted-majority vote of {static GB, static RF, sgd}
    plus the prequential (predict-then-learn) mistakes on each arriving batch.
    """
    X, y = np.asarray(X), np.asarray(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    Xb, yb = Xtr[:n_base], ytr[:n_base]
    if len(np.unique(yb)) < 2:
        return None
    stream = [(Xtr[i:i + batch], ytr[i:i + batch]) for i in range(n_base, len(ytr), batch)]

    static_gb = GBModel().fit(Xb, yb)
    static_rf = RFModel(seed=seed).fit(Xb, yb)
    sgd = SGDClassifier(loss="log_loss", alpha=0.01, class_weight={0: 1.0, 1: 2.0}, random_state=seed)
    sgd.partial_fit(Xb, yb, classes=[0, 1])
    sgd_proba = lambda A: sgd.predict_proba(A)[:, 1]
    retrain = GBModel().fit(Xb, yb)
    w = np.ones(3)  # weights for [static_gb, static_rf, sgd]

    def wm_proba(A):
        P = np.column_stack([static_gb.predict_proba(A), static_rf.predict_proba(A), sgd_proba(A)])
        return (P * (w / w.sum())).sum(axis=1)

    def record(step, mistakes):
        row = {"step": step, "n_seen": n_base + sum(len(b[1]) for b in stream[:step])}
        row["static"] = metrics(yte, static_gb.predict_proba(Xte))
        row["sgd"] = metrics(yte, sgd_proba(Xte))
        row["retrain"] = metrics(yte, retrain.predict_proba(Xte))
        row["wm"] = metrics(yte, wm_proba(Xte))
        row["mistakes"] = mistakes
        return row

    out = [record(0, None)]
    seen_X, seen_y = [Xb], [yb]
    for step, (Xn, yn) in enumerate(stream, start=1):
        # --- predict first (online setting), count mistakes ---
        experts = [static_gb.predict_proba(Xn), static_rf.predict_proba(Xn), sgd_proba(Xn)]
        mist = {
            "static": int(((experts[0] >= .5) != yn).sum()),
            "sgd": int(((experts[2] >= .5) != yn).sum()),
            "wm": int(((wm_proba(Xn) >= .5) != yn).sum()),
            "n": len(yn),
        }
        # --- then learn from the revealed labels ---
        for j, p in enumerate(experts):  # multiplicative weight update
            wrong = (p >= .5) != yn
            loss = wrong[yn == 0].sum() + POS_COST * wrong[yn == 1].sum()
            w[j] *= beta ** loss
        sgd.partial_fit(Xn, yn)
        seen_X.append(Xn); seen_y.append(yn)
        if len(np.unique(np.concatenate(seen_y))) > 1:
            retrain = GBModel().fit(np.vstack(seen_X), np.concatenate(seen_y))
        out.append(record(step, mist))
    return out
