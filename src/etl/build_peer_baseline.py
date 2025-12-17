from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# Buckets untuk price_delta_pct
PRICE_BUCKET_BINS = [-1000, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 1000]
PRICE_BUCKET_LABELS = [
    "<=-25%",
    "-25..-15%",
    "-15..-5%",
    "-5..+5%",
    "+5..+15%",
    "+15..+25%",
    ">+25%",
]


def main():
    features_path = PROCESSED_DIR / "features_listings.parquet"
    if not features_path.exists():
        raise FileNotFoundError(f"Features file not found: {features_path}")
    df = pd.read_parquet(features_path)
    print(f"[INFO] Loaded {len(df):,} rows from {features_path}")

    if "price_num" not in df.columns:
        raise ValueError("price_num column missing in features_listings.parquet")

    # ------------------------------------------------------------------
    # 1) Tentukan peer group yang lebih tajam:
    #    neighbourhood + room_type + accommodates_bin (kalau ada)
    # ------------------------------------------------------------------
    group_cols: list[str] = []

    if "neighbourhood" in df.columns:
        group_cols.append("neighbourhood")

    if "room_type" in df.columns:
        group_cols.append("room_type")

    if "accommodates_bin" in df.columns:
        group_cols.append("accommodates_bin")

    # fallback kalau ada yang hilang
    if not group_cols:
        # worst case: pakai global median saja
        print("[WARN] No group_cols available, using global median only.")
    else:
        print(f"[INFO] Using peer group columns: {group_cols}")

    # ------------------------------------------------------------------
    # 2) Hitung median harga per peer group di Seattle
    # ------------------------------------------------------------------
    if group_cols:
        peer_median = (
            df.groupby(group_cols)["price_num"]
            .median()
            .rename("peer_median_price")
            .reset_index()
        )
        df = df.merge(peer_median, on=group_cols, how="left")
    else:
        df["peer_median_price"] = np.nan

    # fallback ke global median kalau ada group yang kecil / NaN
    global_median = float(df["price_num"].median())
    df["peer_median_price"] = df["peer_median_price"].fillna(global_median)

    # ------------------------------------------------------------------
    # 3) Hitung delta harga vs peer dan bucket statis
    # ------------------------------------------------------------------
    df["price_delta_pct"] = (
        df["price_num"] - df["peer_median_price"]
    ) / df["peer_median_price"]

    df["PriceBucket_static"] = pd.cut(
        df["price_delta_pct"],
        bins=PRICE_BUCKET_BINS,
        labels=PRICE_BUCKET_LABELS,
        include_lowest=True,
    ).astype(str)

    out_path = PROCESSED_DIR / "features_listings_with_peer.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[INFO] Saved listing features with peer baseline to {out_path}")


if __name__ == "__main__":
    main()
