from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

CALENDAR_CSV = DATA_DIR / "calendar.csv"
LISTINGS_CSV = DATA_DIR / "listings_selected.csv"
OUTPUT_PARQUET = PROCESSED_DIR / "booking_features.parquet"

# isi manual kalau mau tandai libur nasional
HOLIDAYS = [
    # "2016-01-01",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["date"].dt.weekday      # 0=Mon..6=Sun
    df["is_weekend"] = df["day_of_week"].isin([4, 5, 6]).astype(int)
    df["month"] = df["date"].dt.month

    def season(m):
        if m in (1, 2, 3):
            return "low"
        if m in (4, 5, 6, 10, 11):
            return "mid"
        return "peak"

    df["season"] = df["month"].apply(season)

    holidays_ts = set(pd.to_datetime(HOLIDAYS)) if HOLIDAYS else set()
    df["is_holiday"] = df["date"].isin(holidays_ts).astype(int)

    return df


def add_competitor_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Gunakan 'effective_price' (calendar.price kalau ada, kalau tidak pakai listing_price_num)
    untuk hitung median kompetitor dan price_bucket.
    """
    group_cols = ["date"]

    g_price = (
        df.groupby(group_cols)["effective_price"]
        .median()
        .rename("competitor_median_price_that_day")
    )

    g_avail = (
        df.groupby(group_cols)["available"]
        .apply(lambda s: (s == "t").mean())
        .rename("competitor_availability_density")
    )

    df = df.merge(g_price, on=group_cols, how="left")
    df = df.merge(g_avail, on=group_cols, how="left")

    # posisi harga vs median kompetitor
    df["price_delta_rel"] = (
        (df["effective_price"] - df["competitor_median_price_that_day"])
        / df["competitor_median_price_that_day"]
    )

    bins = [-1000, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 1000]
    labels = [
        "<=-25%",
        "-25..-15%",
        "-15..-5%",
        "-5..+5%",
        "+5..+15%",
        "+15..+25%",
        ">+25%",
    ]
    df["price_bucket"] = pd.cut(df["price_delta_rel"], bins=bins, labels=labels)

    return df


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    cal = pd.read_csv(CALENDAR_CSV)
    listings = pd.read_csv(LISTINGS_CSV)

    # pastikan kolom ID & price di listings
    if "listing_id" not in listings.columns:
        raise ValueError("listing_id not found in listings_selected.csv")

    if "price_num" in listings.columns:
        listings = listings.rename(columns={"price_num": "listing_price_num"})
    elif "price" in listings.columns:
        listings["listing_price_num"] = pd.to_numeric(
            listings["price"], errors="coerce"
        )
    else:
        raise ValueError("No price or price_num column in listings_selected.csv")

    keep_cols = [
        "listing_id",
        "room_type",
        "property_type",
        "accommodates",
        "minimum_nights",
        "instant_bookable",
        "review_scores_rating",
        "number_of_reviews",
        "listing_price_num",
    ]
    listings_sub = listings[keep_cols]

    # merge calendar + listings info
    df = cal.merge(listings_sub, on="listing_id", how="left")

    # parse tipe data basic
    df["available"] = df["available"].astype(str).str.strip().str.lower()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # instant_bookable: t/f -> 1/0 (kalau di listings masih string)
    df["instant_bookable"] = (
        df["instant_bookable"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["t", "true", "1"])
        .astype(int)
    )

    # ---- EFFECTIVE PRICE ----
    # gunakan calendar.price kalau ada, kalau kosong pakai listing_price_num
    df["effective_price"] = df["price"]
    mask_missing = df["effective_price"].isna()
    df.loc[mask_missing, "effective_price"] = df.loc[mask_missing, "listing_price_num"]

    df = add_time_features(df)
    df = add_competitor_features(df)

    df.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"[INFO] booking_features saved to {OUTPUT_PARQUET} shape={df.shape}")


if __name__ == "__main__":
    main()
