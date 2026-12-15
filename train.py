"""Task 2 - train, compare and check the churn models."""
import json
import os
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import clean_customers, load_raw

DEFAULT_PATH = "data/customers.csv"

# Features: no customer_id, area or area_type (MFN policy) and no
# final_bill_raised (data leakage - used only in the leakage experiment).
NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps",
           "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    """Stratified 75/25 split. Returns X_train, X_test, y_train, y_test."""
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


# AI-assisted (Claude), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Preprocessing + model in ONE pipeline, so fit() sees training rows only."""
    numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())])
    prep_step = ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", prep_step), ("model", model)])


# AI-assisted (Claude), checked by me
def evaluate(pipe, X_test, y_test):
    """Accuracy, precision, recall, F1 (class 1) and the confusion matrix."""
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (Claude), checked by me
def group_report(y_true, y_pred, groups):
    """One row per group: size, actual %, predicted % and recall."""
    # list(...) drops any index, so the three inputs line up by POSITION
    data = pd.DataFrame({"y_true": list(y_true),
                         "y_pred": list(y_pred),
                         "group": list(groups)})
    rows = {}
    for name, part in data.groupby("group", sort=True):
        churners = int((part["y_true"] == 1).sum())
        caught = int(((part["y_true"] == 1) & (part["y_pred"] == 1)).sum())
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(float(part["y_true"].mean()) * 100, 1),
            "predicted_churn_pct": round(float(part["y_pred"].mean()) * 100, 1),
            "recall": round(caught / churners, 3) if churners else 0.0,
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def print_result(name, result):
    print(f"{name:<18} accuracy={result['accuracy']:.3f} "
          f"precision={result['precision']:.3f} recall={result['recall']:.3f} "
          f"f1={result['f1']:.3f} confusion={result['confusion']}")


# AI-assisted (Claude), checked by me
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else DEFAULT_PATH
    df = clean_customers(load_raw(path))

    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)} "
          f"(test churners: {int(y_test.sum())})")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results, fitted = {}, {}
    for name, model in models.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print_result(name, results[name])

    # 5-fold CV on the TRAINING rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(build_pipeline(models["logistic_balanced"]),
                             X_train, y_train, cv=cv, scoring="f1")
    print(f"5-fold CV F1 (logistic_balanced, training rows): "
          f"{scores.mean():.3f} ± {scores.std():.3f}")

    # Leakage experiment: final_bill_raised as a third categorical feature
    leak_cat = CATEGORICAL + ["final_bill_raised"]
    lX_train, lX_test, ly_train, ly_test = split_data(df, FEATURES + ["final_bill_raised"])
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000),
                               categorical=leak_cat).fit(lX_train, ly_train)
    results["leakage"] = evaluate(leak_pipe, lX_test, ly_test)
    print_result("leakage (logistic)", results["leakage"])

    # Fairness check by area_type (area_type is NOT a model feature)
    pred = fitted["logistic_balanced"].predict(X_test)
    groups = df.loc[X_test.index, "area_type"]
    print("Group report (logistic_balanced, test rows, by area_type):")
    print(group_report(y_test, pred, groups).to_string())

    os.makedirs("out", exist_ok=True)
    with open("out/metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())