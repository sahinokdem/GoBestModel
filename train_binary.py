
import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score
from lightgbm import LGBMClassifier

SEED = 42

CATEGORICAL = [
    "origin_city","dest_city",
    "origin_station","dest_station",
    "company_name","company_mode"
]
NUMERIC = ["total_price","total_duration_min","total_legs"]

DERIVED = ["price_per_min"]  # total_price / (1+total_duration_min)

def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_per_min"] = df["total_price"] / (1.0 + df["total_duration_min"].clip(lower=1.0))
    return df

def get_pipeline():
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)

    pre = ColumnTransformer(
        transformers=[
            ("cat", ohe, CATEGORICAL),
            ("num", "passthrough", NUMERIC + DERIVED),
        ]
    )
    clf = LGBMClassifier(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=SEED
    )
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe

def main(args):
    # Load data
    train = pd.read_csv(args.train_csv)
    test  = pd.read_csv(args.test_csv)

    # Sanity check: required columns
    required_cols = set(CATEGORICAL + NUMERIC + ["clicked","booked"])
    missing = required_cols - set(train.columns)
    if missing:
        raise ValueError(f"Train CSV missing columns: {missing}")
    missing2 = required_cols - set(test.columns)
    if missing2:
        raise ValueError(f"Test CSV missing columns: {missing2}")

    # Derived features
    train = add_derived(train)
    test  = add_derived(test)

    label = args.label  # "clicked" or "booked"
    y_tr = train[label].astype(int).values
    y_te = test[label].astype(int).values

    X_tr = train[CATEGORICAL + NUMERIC + DERIVED]
    X_te = test[CATEGORICAL + NUMERIC + DERIVED]

    # Train
    pipe = get_pipeline()
    pipe.fit(X_tr, y_tr)

    # Evaluate
    proba = pipe.predict_proba(X_te)[:,1]
    auc = roc_auc_score(y_te, proba)
    ap  = average_precision_score(y_te, proba)

    print(f"Label={label} | ROC-AUC: {auc:.4f} | PR-AUC: {ap:.4f}")

    # Save
    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, f"rerank_{label}_lgbm_ohe.pkl")
    joblib.dump(pipe, model_path)
    meta = {
        "categorical": CATEGORICAL,
        "numeric": NUMERIC,
        "derived": DERIVED,
        "label": label
    }
    with open(os.path.join(args.out_dir, f"meta_{label}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved:", model_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default="rerank_train.csv")
    parser.add_argument("--test_csv", default="rerank_test.csv")
    parser.add_argument("--label", default="clicked")  # or booked
    parser.add_argument("--out_dir", default="models")
    args = parser.parse_args()
    main(args)
