import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def _find_listings_csv() -> Path:
    """
    Cari listings_selected.csv. Prefer data/processed/ lalu fallback ke data/.
    """
    candidates = [
        PROCESSED_DIR / "listings_selected.csv",
        DATA_DIR / "listings_selected.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find listings_selected.csv in data/ or data/processed/"
    )


def parse_bathrooms(text) -> float:
    if pd.isna(text):
        return np.nan
    s = str(text).lower()
    # ambil angka pertama, misal "1.5 baths" -> 1.5
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return np.nan
    return np.nan


def score_amenities(amenities) -> int:
    if pd.isna(amenities):
        return 0
    s = str(amenities)
    for ch in "[]{}":
        s = s.replace(ch, "")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return len(parts)


def bin_accommodates(x: float) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "UNK"
    if v <= 1:
        return "1"
    elif v == 2:
        return "2"
    elif 3 <= v <= 4:
        return "3-4"
    else:
        return "5+"


def bin_bathrooms(x: float) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "UNK"
    if v <= 1:
        return "1"
    elif 1 < v <= 2:
        return "1-2"
    elif 2 < v <= 3:
        return "2-3"
    else:
        return "3+"


def bin_min_nights(x: float) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "UNK"
    if v <= 1:
        return "1"
    elif 2 <= v <= 3:
        return "2-3"
    elif 4 <= v <= 7:
        return "4-7"
    else:
        return "8+"


REVIEW_SCORE_BINS = [0, 4.5, 4.7, 4.9, 5.1]
REVIEW_SCORE_LABELS = ["<4.5", "4.5-4.7", "4.7-4.9", ">=4.9"]

REVIEWS_COUNT_BINS = [-1, 0, 10, 50, 1e9]
REVIEWS_COUNT_LABELS = ["0", "1-10", "11-50", ">50"]


def main():
    listings_path = _find_listings_csv()
    print(f"[INFO] Loading listings from {listings_path}")
    df = pd.read_csv(listings_path)

    # target price_num kalau belum ada
    if "price_num" not in df.columns and "price" in df.columns:
        df["price_num"] = (
            df["price"]
            .astype(str)
            .str.replace("[$,]", "", regex=True)
            .astype(float)
        )

    # bathrooms_float
    if "bathrooms_float" not in df.columns:
        if "bathrooms_text" in df.columns:
            df["bathrooms_float"] = df["bathrooms_text"].apply(parse_bathrooms)
        elif "bathrooms" in df.columns:
            df["bathrooms_float"] = df["bathrooms"].astype(float)
        else:
            df["bathrooms_float"] = np.nan

    # amenity_score
    df["amenity_score"] = df.get("amenities", pd.Series(index=df.index)).apply(
        score_amenities
    )

    # bins utama
    df["accommodates_bin"] = df["accommodates"].apply(bin_accommodates)
    df["bathrooms_bin"] = df["bathrooms_float"].apply(bin_bathrooms)
    df["minnights_bin"] = df["minimum_nights"].apply(bin_min_nights)

    if "review_scores_rating" in df.columns:
        df["rating_bin"] = pd.cut(
            df["review_scores_rating"],
            bins=REVIEW_SCORE_BINS,
            labels=REVIEW_SCORE_LABELS,
            include_lowest=True,
        ).astype(str)
    else:
        df["rating_bin"] = "UNK"

    if "number_of_reviews" in df.columns:
        df["reviews_bin"] = pd.cut(
            df["number_of_reviews"],
            bins=REVIEWS_COUNT_BINS,
            labels=REVIEWS_COUNT_LABELS,
            include_lowest=True,
        ).astype(str)
    else:
        df["reviews_bin"] = "UNK"

    # amenity_bin kasar
    df["amenity_bin"] = pd.cut(
        df["amenity_score"],
        bins=[-1, 5, 15, 1000],
        labels=["low", "medium", "high"],
        include_lowest=True,
    ).astype(str)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "features_listings.parquet"

    # kolom akhir
    cols_keep = []
    for col in [
        "listing_id",
        "room_type",
        "property_type",
        "accommodates",
        "bedrooms",
        "beds",
        "bathrooms_float",
        "bathrooms_text",
        "amenity_score",
        "amenity_bin",
        "latitude",
        "longitude",
        "minimum_nights",
        "instant_bookable",
        "review_scores_rating",
        "number_of_reviews",
        "host_is_superhost",
        "price_num",
        "accommodates_bin",
        "bathrooms_bin",
        "minnights_bin",
        "rating_bin",
        "reviews_bin",
        # neighbourhood dkk boleh ikut kalau ada, tapi bukan fitur utama
        "neighbourhood",
        "neighbourhood_group",
        "city",
        "state",
        "zipcode",
        "market",
    ]:
        if col in df.columns:
            cols_keep.append(col)

    df[cols_keep].to_parquet(out_path, index=False)
    print(f"[INFO] Saved listing features to {out_path}")


if __name__ == "__main__":
    main()
