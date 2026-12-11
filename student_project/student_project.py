# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""



from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# Using this to find the CSVs
ROOT = Path(__file__).resolve().parents[1]

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    if path is None:
        # Searching the loctions in priority order, the mini file first, then the full file
        candidates = [
            ROOT / "student-mat-mini.csv", ROOT / "datasets" / "student-mat-mini.csv",
            ROOT / "datasets" / "student-mat.csv", ROOT / "student-mat.csv", 
            Path("datasets/student-mat-mini.csv"), Path("datasets/student-mat.csv"),
        ]

        # Helpful explicit error rather than returning None
        # Students should implement the loading logic described above.
        path = next((p for p in candidates if Path(p).exists()), None)
        if path is None:
            raise FileNotFoundError(
                "load_data() is not implemented. Please load 'student-mat-mini.csv' (repo root) "
                "or 'datasets/student-mat-mini.csv' and return a pandas DataFrame. "
                "See scripts/generate_mini_dataset.py for generating the mini CSV."
            )
    path = Path(path)  # Accept str or Path from the caller

    # Take a look at the header row only, to determine the separator used by the file.
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()

    #  If the number of ';' characters in the header exceeds the number of ',' characters,
    #  it indicates the use of the UCI format; otherwise, it is a standard CSV file.
    semcln = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, semcln=semcln)    


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),                    # Average final grade
        "median_absences": float(df["absences"].median()),    # Typical number of absences
        "n_rows": int(len(df)),                               # Number of students
        "at_risk_rate": float((df["G3"] < 10).mean()),        # Students at risk with G3 < 10
    }



def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    return load_data().corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    # Creating a copy to prevent modification of the caller's data; clearing the indices from 0 to n-1
    df = df.copy().reset_index(drop=True)
    at_risk = (df["G3"] < 10).astype(int)    # 1 = at risk, 0 = not at risk

    # Remove the grade columns (and any stal targets) so that the model cannot "cheat" by using them
    df = df.drop(columns=[c for c in ["G1", "G2", "G3", "at_risk"] if c in df.columns])

    # Imputation using the median for numerical values, and the most frequent value for text columns
    for column in df.columns:
        if df[column].isnull().any():           # Only touch the columns that already contain gaps.
            if pd.api.types.is_numeric_dtype(df[column]):
                df[column] = df[column].fillna(df[column].median())    # The median is resistant to outliers
            else:
                df[column] = df[column].fillna(df[column].mode().iloc[0])    # Mode is the most common category

    # Apply one-hot encoding to all text columns (so that no columns of type 'object' remain)
    category_columns = df.select_dtypes(include=["object", "category", "string"]).columns

    # It removes one dummy variable for each column to avoid redundant (linearly dependent) features
    df = pd.get_dummies(df, columns=list(category_columns), drop_first=True, dtype=float)
    df = df.astype(float)    # Make every column of a floating-point type

    # Scaling to [0, 1] so canstant columns become 0
    minmum, maxmum = df.min(), df.max()           # min and max per column
    domain = (maxmum - minmum).replace(0, 1.0)    # Avoide deviding by 0
    df = (df - minmum) / domain    

    df["at_risk"] = at_risk.values    # Append the target at the end, without changing the scale
    return df
        

# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
  
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler

    # If no training data is provided, generate it from the default dataset
    if X_train is None or y_train is None:
        proce = preprocess_data(load_data())
        X_train = proce.drop(columns=["at_risk"])   # Features
        y_train = proce["at_risk"]    # Target

    # Scale each numerical column to the range [0, 1]; leave the other columns as they are, without any changes
    preprocessor = ColumnTransformer(
        [("num", MinMaxScaler(), make_column_selector(dtype_include=np.number))],
        remainder="passthrough",
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),    # The 1 step of scaling
            (
                "classifier",                  # The 2 step is the boosted trees
                GradientBoostingClassifier(
                    n_estimators=100,      # 100 boosting rounds
                    learning_rate=0.05,    # Small steps, with each tree contributing a tiny amount
                    max_depth=2,           # Shallow trees to reduce overfitting
                    subsample=0.8,         # Each tree sees 80% of the rows, chosen at random
                    random_state=42,       # Reproducible results
                )
            )
        ]
    )
    model.fit(X_train, y_train)
    return model
    


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------

def _gini(n_pos, n):
    # Gini impurity for a node containing n_pos positive instances out of n samples (for two classes)
    p = n_pos / n          # Fraction of class 1
    return 2.0 * p * (1.0 - p)     # 1 – p^2 – (1 – p)^2 simplified to 2p(1 – p)


class DecisionTree:
    """
    A binary decision tree (using Gini impurity), implemented exclusively with the NumPy library.
    The tree is stored as a structure of nested dictionaries. Leaf nodes contain the probability (for class 1).
    The `max_features` parameter (accepting `None`, `"sqrt"`, or an `int`) allows each split to consider
    only a random subset of the columns—a requirement for a random forest.

    """

    def __init__(self, max_depth=None, min_samples_split=2, max_features=None, random_state=None):
        self.max_depth = max_depth                   # Grow until pure
        self.min_samples_split = min_samples_split   # No split of nodes smaller than this
        self.max_features = max_features             # None, "sqrt", or an int
        self.random_state = random_state             # Initial value for subsampling features
        self.tree = None

    # -----Training-----
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)  # It accepts DataFrame objects or lists, and operates on arrays of type float
        y = np.asarray(y).astype(int)   # Labels as 0, 1 integers
        self._rng = np.random.RandomState(self.random_state)   # The tree own generator
        self.n_features = X.shape[1]
        self.tree = self.build(X, y, depth=0)    # The tree grows recursively from the root
        return self

    def _n_try(self):
        # The number of features to consider at eash split
        if self.max_features is None:
            return self.n_features_      # Using all features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(self.n_features_)))    # Usual Random Forest choice
        # Constrained to a range between 1 and the number of features
        return max(1, min(int(self.max_features), self.n_features_))
        
    def _best_split(self, X, y):
        # Find the pair (feature, threshold) that yields the lowest value for the "weighted Gini" coefficient;
        # if no useful option exists, the result is (None, None).
        n = len(y)
        total_pos = y.sum()
        # Start from the impurity of parent; any split must surpass this origin to be worth make
        best = (None, None, _gini(total_pos, n))    # (feature, threshold, impurity)

        # Randomly select the columns that this split might consider (without repetition)
        feats = self._rng.choice(self.n_features_, self._n_try(), replace=False)
        for f in feats:
            order = np.argsort(X[:, f], kind="stable")     # Sorting the rows by this feature
            x_s, y_s = X[order, f], y[order]

            # For each possible cut point, calculate the number of positive cases/rows on the left side
            left_pos = np.cumsum(y_s)[:-1]
            left_n = np.arange(1, n)
            valid = x_s[1:] != x_s[:-1]      # Split is performed only between different values

            if not valid.any():     # No split feature is constant
                continue

            right_pos = total_pos - left_pos     # The rest goes to the right
            right_n = n - left_n

            p_l, p_r = left_pos / left_n, right_pos / right_n      # Class 1 rate on each side

            # The weighted average Gini coefficient for the two resulting children, calculated for 
            # all cut points simultaneously (in a vectorized manner)
            w_g_imp = (left_n * 2 * p_l * (1 - p_l) + right_n * 2 * p_r * (1 - p_r)) / n
            w_g_imp = np.where(valid, w_g_imp, np.inf)       # Excluding cut operations between identical values
            i = int(np.argmin(w_g_imp))           # Best cut for this feature

            # Keep it only if it is better than the best result achieved so far (using a small margin helps avoid 
            # the noise effect resulting from floating-point numbers)
            if w_g_imp[i] < best[2] - 1e-12:
                best = (f, (x_s[i] + x_s[i + 1]) / 2.0, w_g_imp[i])      # Threshold is the midpoint of the two values
        return best[0], best[1]        


    def _build(self, X, y, depth):
        # Grow the tree recursively; it returns a dictionary representing either a leaf or a split-node
        n = len(y)
        p = float(y.mean()) if n else 0.0       # P(Class 1) at this node, to protect against empty nodes
        leaf = {"leaf": True, "p": p}

        # Stopping due to an insufficient number of samples, or because the node has already become pure 
        # (containing only 0 or only 1).
        if n < self.min_samples_split or p in (0.0, 1.0):
            return leaf 

        # The stop-depth limit has been reached
        if self.max_depth is not None and depth >= self.max_depth:
            return leaf
        f, t = self._best_split(X, y)

        # No split improves impurity
        if t is None:
            return leaf
        
        mask = X[:, f] <= t
        return{
            "leaf": False, "feature": int(f), "threshold":float(t),
            "left": self._build(X[mask], y[mask], depth + 1),
            "right": self._build(X[~mask], y[~mask], depth + 1),
        }


    # -----Prediction-----
    def _predict_row(self, row):
        # Trace the path of a single sample from the root down to a leaf,
        # and return the probability associated with that leaf
        node = self.tree
        while not node["leaf"]:
            # Threshold moves to the left, consistent with how the split is performed in _build
            node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        return node["p"]

    def predict_probablity(self, X):
        """
        P(class 1) for each row
        """
        if self.tree is None:
            raise RuntimeError("Call fit first")     # Avoid making predictions before training
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_row(r) for r in X])

    def predict(self, X):
        # Set the probability threshold at 0.5 to obtain a 0/1 classification
        return (self.predict_probablity(X) >= 0.5).astype(int)
    
    

class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)

        # The main generator powers the sampling and tree-seed operations
        ms_gen = np.random.RandomState(self.random_state)
        n = len(y)
        size = n if self.sample_size is None else int(self.sample_size)

        # Performing a reset ensures that calling the `fit` function twice does not result in an accumulation of trees
        self.trees = []     
        for _ in range(self.n_estimators):
            idx = ms_gen.choice(n, size=size, replace=True)    # Boostrap sample
            tree = DecisionTree(
                max_depth=self.max_depth,
                max_features="sqrt",   # Selecting a random subset of features at each split point decorrelates the trees
                random_state=ms_gen.randint(0, 2**31 - 1),       # A different seed for every tree
            )
            tree.fit(X[idx], y[idx])      # Train this tree on its own boostrap sample
            self.trees.append(tree)
        return self    

    def predict_probablity(self, X):
        """
        Average class 1 probabilities for the trees
        """
        X = np.asarray(X, dtype=float)
        return np.mean([t.predict_probability(X) for t in self.trees], axis=0)      # Average across trees

    def predict(self, X):
        """
        Majority vote across the trees
        """
        X = np.asarray(X, dtype=float)
        votes = np.array([t.predict(X) for t in self.trees])      # (trees, rows)
        return (votes.mean(axis=0) >= 0.5).astype(int)         # Class 1 if at least half trees vote 1
