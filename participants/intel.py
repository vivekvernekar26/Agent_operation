"""
intel.py - Intel classifier and trust scorer for Operation Dead Drop.

Public API:
    intel_priors(sim) -> (mine_prior, file_prior)
    mine_prior: {cell: probability_of_mine}
    file_prior: {cell: probability_of_file}

Loads the trained classifier from models/intel_clf.joblib and
the cost-based thresholds from models/intel_threshold.joblib.

If models are missing, falls back to a quick logistic regression fit.
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")

# Default thresholds (cost-based: MINE/CLEAR ~0.98, FILE ~0.4)
DEFAULT_THRESHOLDS = {"MINE": 0.98, "CLEAR": 0.98, "FILE": 0.40}

SIZE = 8


def _all_cells():
    return [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]


def _load_or_train(sim):
    """Load saved model or train a quick logistic regression fallback."""
    clf_path = os.path.join(MODEL_DIR, "intel_clf.joblib")
    thr_path = os.path.join(MODEL_DIR, "intel_threshold.joblib")

    try:
        import joblib
        clf = joblib.load(clf_path)
        thresholds = joblib.load(thr_path)
        return clf, thresholds
    except Exception:
        pass

    # Fallback: quick train on intel_history.csv
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder

        df = pd.read_csv(sim.data_path("intel_history.csv"))
        cat_cols = ["claim", "source"]
        num_cols = ["age_hrs", "corroborations", "signal"]
        X = df[cat_cols + num_cols]
        y = df["accurate"].values

        pre = ColumnTransformer([
            ("ohe", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ], remainder="passthrough")
        clf = Pipeline([("prep", pre), ("clf", LogisticRegression(max_iter=500))])
        clf.fit(X, y)
        thresholds = DEFAULT_THRESHOLDS.copy()
        return clf, thresholds
    except Exception as e:
        print(f"[intel] WARNING: could not load or train model: {e}")
        return None, DEFAULT_THRESHOLDS.copy()


def _score_reports(clf, thresholds, reports_df):
    """
    Score live reports and return dict of {cell: (mine_p, file_p)}.
    mine_p / file_p are raw trusted signals, NOT probabilities.
    """
    cat_cols = ["claim", "source"]
    num_cols = ["age_hrs", "corroborations", "signal"]
    X = reports_df[cat_cols + num_cols]

    if clf is not None:
        try:
            probs = clf.predict_proba(X)[:, 1]
        except Exception:
            probs = np.full(len(X), 0.5)
    else:
        probs = np.full(len(X), 0.5)

    results = {}
    for i, row in reports_df.iterrows():
        cell = (int(row["row"]), int(row["col"]))
        claim = row["claim"]
        p_accurate = probs[i] if clf is not None else 0.5
        thr = thresholds.get(claim, 0.98)
        trusted = p_accurate >= thr

        if cell not in results:
            results[cell] = {"mine_signal": 0.0, "file_signal": 0.0,
                              "mine_count": 0, "file_count": 0}

        if trusted:
            if claim == "MINE":
                results[cell]["mine_signal"] += p_accurate
                results[cell]["mine_count"] += 1
            elif claim == "FILE":
                results[cell]["file_signal"] += p_accurate
                results[cell]["file_count"] += 1
            # CLEAR: slightly reduces mine probability
            elif claim == "CLEAR":
                results[cell]["mine_signal"] -= p_accurate * 0.5
        else:
            # Weak untrusted signal (much lower weight)
            if claim == "MINE":
                results[cell]["mine_signal"] += p_accurate * 0.1
            elif claim == "FILE":
                results[cell]["file_signal"] += p_accurate * 0.1

    return results


def intel_priors(sim):
    """
    Load and score live intel reports for this map.

    Returns
    -------
    mine_prior : dict {(row,col): float}  - mine probability per cell
    file_prior : dict {(row,col): float}  - file probability per cell
    Both dicts cover all 64 cells; values are in [0,1] and file_prior sums to 1.
    """
    all_cells = _all_cells()

    # Initialize uniform priors
    mine_base = 4.0 / 64.0   # expected ~4 mines / 64 cells
    file_base = 1.0 / 64.0

    mine_prior = {c: mine_base for c in all_cells}
    file_prior = {c: file_base for c in all_cells}

    try:
        clf, thresholds = _load_or_train(sim)
        reports = pd.read_csv(sim.map_path("intel_live.csv"))
        scored = _score_reports(clf, thresholds, reports)

        # Apply scored signals as adjustments
        for cell, scores in scored.items():
            if cell not in mine_prior:
                continue
            ms = scores["mine_signal"]
            fs = scores["file_signal"]
            # Clamp and apply
            mine_prior[cell] = float(np.clip(mine_base + ms * 0.3, 0.01, 0.99))
            if fs > 0:
                file_prior[cell] = float(np.clip(file_base + fs * 0.5, 0.01, 1.0))

    except Exception as e:
        print(f"[intel] WARNING in intel_priors: {e}")

    # Normalize file_prior
    total = sum(file_prior.values())
    if total > 0:
        file_prior = {c: v / total for c, v in file_prior.items()}

    return mine_prior, file_prior
