# src/pricing/recommend_price.py
import argparse, json, pickle
import pandas as pd, numpy as np
from pgmpy.inference import VariableElimination
from ..utils.paths import DATA_PROCESSED, MODELS_BN, MODELS_REG
from ..utils import bins as B

BUCKET_TO_FACTOR = {
    "<=-25%": 0.75,
    "-25..-15%": 0.80,
    "-15..-5%": 0.90,
    "-5..+5%": 1.00,
    "+5..+15%": 1.10,
    "+15..+25%": 1.20,
    ">+25%": 1.30,
}

def _augment_bins(row: dict) -> dict:
    """Tambahkan kolom binned yang sama seperti saat training BN."""
    r = dict(row)
    if "review_scores_rating" in r and pd.notna(r["review_scores_rating"]):
        r["rating_bin"] = pd.cut(
            pd.Series([r["review_scores_rating"]]),
            B.REVIEW_SCORE_BINS, labels=B.REVIEW_SCORE_LABELS
        ).iloc[0]
    if "number_of_reviews" in r and pd.notna(r["number_of_reviews"]):
        r["reviews_bin"] = pd.cut(
            pd.Series([r["number_of_reviews"]]),
            B.REVIEWS_COUNT_BINS, labels=B.REVIEWS_COUNT_LABELS
        ).iloc[0]
    if "amenity_score" in r and pd.notna(r["amenity_score"]):
        r["amenity_bin"] = pd.cut(
            pd.Series([r["amenity_score"]]),
            [-1, 0, 2, 99], labels=["none", "1-2", "3+"]
        ).iloc[0]
    if "bathrooms_float" in r and pd.notna(r.get("bathrooms_float")):
        r["bathrooms_bin"] = pd.cut(
            pd.Series([r["bathrooms_float"]]),
            [0, 1, 2, 3, 99], labels=["1", "1-2", "2-3", "3+"]
        ).iloc[0]
    if "minimum_nights" in r and pd.notna(r["minimum_nights"]):
        r["minnights_bin"] = pd.cut(
            pd.Series([r["minimum_nights"]]),
            [0, 1, 3, 7, 9999], labels=["1", "2-3", "4-7", "8+"]
        ).iloc[0]
    return r

def main(args):
    # 1) Ambil satu baris listing & anchor peer median
    df = pd.read_parquet(DATA_PROCESSED / "features_listings_with_peer.parquet")
    if args.row_index < 0 or args.row_index >= len(df):
        raise IndexError("row_index out of range.")
    row = df.iloc[args.row_index].to_dict()
    peer = float(row.get("peer_median_price", np.nan))

    # 2) Regressor untuk harga absolut (pakai model yang sudah dilatih)
    with open(MODELS_REG / "price_reg.pkl", "rb") as f:
        reg = pickle.load(f)
    cols = json.load(open(MODELS_REG / "feature_columns.json"))
    X = pd.DataFrame([{k: row.get(k) for k in (cols["num"] + cols["cat"])}])
    price_reg = float(reg.predict(X)[0])

    # 3) BN untuk bucket harga (relative vs peer)
    with open(MODELS_BN / "bn_model.pkl", "rb") as f:
        model = pickle.load(f)
    infer = VariableElimination(model)

    # Evidence harus sesuai node BN; pakai row yang sudah dibinning
    row_aug = _augment_bins(row)
    evidence = {}
    for v in model.nodes():
        if v == "PriceBucket_static":
            continue
        if v in row_aug and pd.notna(row_aug[v]):
            val = row_aug[v]
            evidence[v] = str(val) if not isinstance(val, str) else val

    # Kompatibel dengan pgmpy (DiscreteFactor vs dict)
    res = infer.query(variables=["PriceBucket_static"], evidence=evidence)
    if hasattr(res, "state_names") and hasattr(res, "values"):
        q = res  # DiscreteFactor
    else:
        q = res["PriceBucket_static"]  # dict-like

    labels = list(q.state_names["PriceBucket_static"])
    probs = q.values
    best_idx = int(np.argmax(probs))
    bucket = labels[best_idx]
    p_bucket = float(probs[best_idx])

    # 4) Gabungkan BN (relative) + Regressor (absolute) + uplift weekend/holiday
    factor = BUCKET_TO_FACTOR.get(bucket, 1.0)
    base = peer if not np.isnan(peer) else price_reg
    price_bn = float(base * factor)

    uplift = (1.10 if args.weekend_flag else 1.0) * (1.15 if args.holiday_flag else 1.0)
    final_price = float(np.mean([price_reg, price_bn]) * uplift)

    print(json.dumps({
        "row_index": args.row_index,
        "peer_median": peer,
        "regression_price": price_reg,
        "bn_bucket": bucket,
        "bn_bucket_prob": p_bucket,
        "bn_price_from_bucket": price_bn,
        "uplift_weekend": bool(args.weekend_flag),
        "uplift_holiday": bool(args.holiday_flag),
        "final_price_recommendation": final_price
    }, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--row_index", type=int, default=0)
    ap.add_argument("--weekend_flag", type=int, default=0)
    ap.add_argument("--holiday_flag", type=int, default=0)
    main(ap.parse_args())
