"""
train_models.py - Offline training for Operation Dead Drop intel classifier.

Usage:
    python train_models.py

Trains on data/intel_history.csv and saves:
    models/intel_clf.joblib   - best classifier (gradient boosting or logistic)
    models/intel_threshold.joblib  - cost-based thresholds per claim type

Outputs confusion matrix, ROC curve (saved as models/roc_curve.png), AUC.
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
import joblib
import warnings
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MODEL_DIR = os.path.join(HERE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_features(df):
    """Extract features from intel dataframe."""
    # Encode categorical: claim, source
    cat_cols = ["claim", "source"]
    num_cols = ["age_hrs", "corroborations", "signal"]
    return df[cat_cols + num_cols]


def build_pipeline(clf):
    """Wrap a classifier in a column-transformer pipeline."""
    cat_cols = ["claim", "source"]
    num_cols = ["age_hrs", "corroborations", "signal"]

    preprocessor = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ], remainder="passthrough")  # num_cols pass through

    return Pipeline([
        ("prep", preprocessor),
        ("clf", clf)
    ])


def compute_cost_thresholds(pipeline, X_val, y_val, claim_col):
    """
    For each claim type, find the threshold that minimises expected cost.
    Costs:
      MINE/CLEAR wrong action: -50
      Ignoring correct:        -1
    """
    thresholds = {}
    claim_types = X_val[claim_col].unique()

    for ct in claim_types:
        mask = X_val[claim_col] == ct
        if mask.sum() == 0:
            continue
        Xc = X_val[mask]
        yc = y_val[mask]
        probs = pipeline.predict_proba(Xc)[:, 1]

        # Cost at threshold t: act if p >= t
        # Wrong action cost: p_wrong_act = P(inaccurate) * act = (1-p) * (p>=t)
        # Missed correct cost: P(accurate) * miss = p * (p<t)
        # We want E[cost] = sum over samples
        best_t = 0.5
        best_cost = float("inf")
        for t in np.linspace(0.01, 0.99, 99):
            act = probs >= t
            # Cost if acting on wrong intel: weight=-50
            # Cost if ignoring right intel: weight=-1
            cost = 0.0
            for pi, yi, ai in zip(probs, yc, act):
                if ai:
                    if yi == 0:  # inaccurate, we acted
                        if ct in ("MINE", "CLEAR"):
                            cost += 50
                        else:  # FILE
                            cost += 5
                    # else accurate + acted: 0 cost
                else:
                    if yi == 1:  # accurate, we ignored
                        cost += 1
            if cost < best_cost:
                best_cost = cost
                best_t = t
        thresholds[ct] = best_t

    return thresholds


def main():
    df = pd.read_csv(os.path.join(DATA_DIR, "intel_history.csv"))
    X = load_features(df)
    y = df["accurate"].values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Try logistic regression
    lr_pipe = build_pipeline(LogisticRegression(max_iter=1000, C=1.0))
    lr_scores = cross_val_score(lr_pipe, X, y, cv=cv, scoring="roc_auc")
    print(f"Logistic Regression CV AUC: {lr_scores.mean():.4f} ± {lr_scores.std():.4f}")

    # Try gradient boosting
    gb_pipe = build_pipeline(GradientBoostingClassifier(n_estimators=100, random_state=42))
    gb_scores = cross_val_score(gb_pipe, X, y, cv=cv, scoring="roc_auc")
    print(f"Gradient Boosting  CV AUC: {gb_scores.mean():.4f} ± {gb_scores.std():.4f}")

    # Pick best
    if gb_scores.mean() >= lr_scores.mean():
        best_pipe = gb_pipe
        best_name = "GradientBoosting"
    else:
        best_pipe = lr_pipe
        best_name = "LogisticRegression"
    print(f"\nSelected: {best_name}")

    # Fit on all data
    best_pipe.fit(X, y)

    # Confusion matrix on training set (approximate)
    y_pred = best_pipe.predict(X)
    cm = confusion_matrix(y, y_pred)
    print(f"\nConfusion Matrix (train):\n{cm}")

    # ROC AUC on train
    y_prob = best_pipe.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, y_prob)
    print(f"Train AUC: {auc:.4f}")

    # ROC curve
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fpr, tpr, _ = roc_curve(y, y_prob)
        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, label=f"{best_name} AUC={auc:.3f}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title("Intel Classifier ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, "roc_curve.png"))
        plt.close()
        print("ROC curve saved to models/roc_curve.png")
    except Exception as e:
        print(f"Could not save ROC curve: {e}")

    # Cost-based thresholds
    thresholds = compute_cost_thresholds(best_pipe, X, y, "claim")
    print(f"\nCost-based thresholds per claim type: {thresholds}")

    # Save
    joblib.dump(best_pipe, os.path.join(MODEL_DIR, "intel_clf.joblib"))
    joblib.dump(thresholds, os.path.join(MODEL_DIR, "intel_threshold.joblib"))
    print("\nSaved: models/intel_clf.joblib, models/intel_threshold.joblib")

    # Save metrics for ml_report
    metrics = {
        "classifier": best_name,
        "cv_auc_mean": float(gb_scores.mean() if best_name == "GradientBoosting" else lr_scores.mean()),
        "cv_auc_std": float(gb_scores.std() if best_name == "GradientBoosting" else lr_scores.std()),
        "train_auc": float(auc),
        "confusion_matrix": cm.tolist(),
        "thresholds": thresholds,
        "lr_auc": float(lr_scores.mean()),
        "gb_auc": float(gb_scores.mean()),
    }
    import json
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved: models/metrics.json")


if __name__ == "__main__":
    main()
