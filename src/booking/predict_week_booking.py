from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import joblib

# --- Paths ----------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

LISTINGS_FEATS = PROCESSED_DIR / "features_listings_with_peer.parquet"
BOOKING_MODEL_PATH = MODELS_DIR / "booking" / "booking_clf.pkl"
BOOKING_FEATS = PROCESSED_DIR / "booking_features.parquet"  # buat ambil avg density

# Kalau mau konsisten dengan HOLIDAYS di ETL:
HOLIDAYS = [
    # "2016-01-01",
]


def _season_from_month(m: int) -> str:
    if m in (1, 2, 3):
        return "low"
    if m in (4, 5, 6, 10, 11):
        return "mid"
    return "peak"


def _make_time_features(date: pd.Timestamp) -> dict:
    dow = date.weekday()  # 0=Mon..6=Sun
    is_weekend = int(dow in (4, 5, 6))
    month = date.month
    season = _season_from_month(month)
    is_holiday = int(date.normalize() in set(pd.to_datetime(HOLIDAYS))) if HOLIDAYS else 0
    return {
        "date": date,
        "day_of_week": dow,
        "is_weekend": is_weekend,
        "season": season,
        "is_holiday": is_holiday,
    }


def _load_competitor_density_default() -> float:
    """Ambil rata-rata global competitor_availability_density dari data historis."""
    df = pd.read_parquet(BOOKING_FEATS, columns=["competitor_availability_density"])
    return float(df["competitor_availability_density"].mean())


def predict_week_for_listing(row_index: int, start_date: str, base_price: float | None = None):
    """
    Hitung probabilitas 'booked' untuk 7 hari ke depan
    untuk satu listing (by row_index di features_listings_with_peer).

    Parameters
    ----------
    row_index : int
        Index baris di features_listings_with_peer.parquet
    start_date : str
        Tanggal mulai dalam format 'YYYY-MM-DD'
    base_price : float or None
        Harga yang mau dicek. Kalau None, pakai price_num dari listing.

    Returns
    -------
    DataFrame dengan kolom:
      - date
      - effective_price
      - prob_booked
      - prob_vacant
    """
    # load listing features
    listings = pd.read_parquet(LISTINGS_FEATS)
    row = listings.iloc[row_index].copy()

    # ambil static info
    review_score = row.get("review_scores_rating")
    review_count = row.get("number_of_reviews")
    minimum_nights = row.get("minimum_nights")
    room_type = row.get("room_type")
    peer_median = row.get("peer_median_price", np.nan)
    listing_price = row.get("price_num", np.nan)

    if pd.isna(peer_median):
        peer_median = listing_price

    if base_price is None:
        base_price = float(listing_price)

    # load model
    model = joblib.load(BOOKING_MODEL_PATH)

    # default competitor density
    default_density = _load_competitor_density_default()

    start_dt = pd.to_datetime(start_date)

    rows = []
    for offset in range(7):
        d = start_dt + timedelta(days=offset)
        t_feats = _make_time_features(d)

        effective_price = base_price  # kalau mau weekend uplift, bisa diubah di sini

        competitor_median = peer_median  # approx
        competitor_density = default_density

        # price bucket
        if competitor_median and competitor_median > 0:
            price_delta_rel = (effective_price - competitor_median) / competitor_median
        else:
            price_delta_rel = 0.0

        bins = [-1000, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 1000]
        labels = ["<=-25%", "-25..-15%", "-15..-5%", "-5..+5%", "+5..+15%", "+15..+25%", ">+25%"]
        price_bucket = pd.cut([price_delta_rel], bins=bins, labels=labels)[0]

        feat_row = {
            # numeric
            "effective_price": effective_price,
            "competitor_median_price_that_day": competitor_median,
            "competitor_availability_density": competitor_density,
            "review_scores_rating": review_score,
            "number_of_reviews": review_count,
            "minimum_nights": minimum_nights,
            "is_weekend": t_feats["is_weekend"],
            "is_holiday": t_feats["is_holiday"],
            # categorical
            "day_of_week": t_feats["day_of_week"],
            "season": t_feats["season"],
            "room_type": room_type,
            "price_bucket": price_bucket,
        }

        rows.append({**{"date": d.date()}, **feat_row})

    # DataFrame fitur buat model
    df_feats = pd.DataFrame(rows)

    X = df_feats[
        [
            "effective_price",
            "competitor_median_price_that_day",
            "competitor_availability_density",
            "review_scores_rating",
            "number_of_reviews",
            "minimum_nights",
            "is_weekend",
            "is_holiday",
            "day_of_week",
            "season",
            "room_type",
            "price_bucket",
        ]
    ]

    proba = model.predict_proba(X)[:, 1]
    df_feats["prob_booked"] = proba
    df_feats["prob_vacant"] = 1.0 - proba

    # buat enak dipakai di UI: jadikan persen
    df_feats["prob_booked_pct"] = (df_feats["prob_booked"] * 100).round(1)
    df_feats["prob_vacant_pct"] = (df_feats["prob_vacant"] * 100).round(1)

    return df_feats[["date", "effective_price", "prob_booked_pct", "prob_vacant_pct"]]


if __name__ == "__main__":
    # contoh pemakaian CLI:
    # python -m src.booking.predict_week_booking 0 2016-01-04
    import sys

    if len(sys.argv) < 3:
        print("Usage: python -m src.booking.predict_week_booking <row_index> <start_date YYYY-MM-DD> [base_price]")
        raise SystemExit(1)

    row_index = int(sys.argv[1])
    start_date = sys.argv[2]
    base_price = float(sys.argv[3]) if len(sys.argv) >= 4 else None

    df_out = predict_week_for_listing(row_index, start_date, base_price)
    print(df_out.to_string(index=False))
