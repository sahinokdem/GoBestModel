import argparse
import numpy as np
import pandas as pd
import joblib

def ndcg_at_k(y_true, y_score, k=10):
    order = np.argsort(-y_score)
    y_sorted = y_true[order][:k]
    gains = (2**y_sorted - 1) / np.log2(np.arange(2, len(y_sorted)+2))
    dcg = gains.sum()
    ideal = np.sort(y_true)[::-1][:k]
    gains_i = (2**ideal - 1) / np.log2(np.arange(2, len(ideal)+2))
    idcg = gains_i.sum()
    return float(dcg / idcg) if idcg > 0 else 0.0

def group_ndcg(df, k=10):
    vals = []
    for _, g in df.groupby(["origin_city","dest_city"]):
        y = g["__y__"].values.astype(int)
        s = g["__score__"].values.astype(float)
        vals.append(ndcg_at_k(y, s, k))
    return float(np.mean(vals)) if vals else 0.0

def main(args):
    df = pd.read_csv(args.test_csv)
    pipe = joblib.load(args.model_path)

    label = args.label  # "clicked" or "booked"
    if label not in df.columns:
        raise ValueError(f"Label '{label}' not found in {args.test_csv}")
    y = df[label].astype(int).values

    # same derived feature as training
    df["price_per_min"] = df["total_price"] / (1.0 + df["total_duration_min"].clip(lower=1.0))

    X = df[[
        "origin_city","dest_city","origin_station","dest_station",
        "company_name","company_mode",
        "total_price","total_duration_min","total_legs","price_per_min"
    ]]

    score = pipe.predict_proba(X)[:,1]

    out = df.copy()
    out["__y__"] = y
    out["__score__"] = score

    ndcg10 = group_ndcg(out, k=10)
    print(f"NDCG@10 (grouped by origin/dest): {ndcg10:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv", default="rerank_test.csv")
    parser.add_argument("--model_path", default="models/rerank_clicked_lgbm_ohe.pkl")
    parser.add_argument("--label", default="clicked")  # clicked|booked
    args = parser.parse_args()
    main(args)
