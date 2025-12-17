from __future__ import annotations

from pathlib import Path
from typing import Optional, List, Dict, Any

import inspect
import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# ---------------- Paths ----------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

FEATURES_PATH = PROCESSED_DIR / "features_listings_with_peer.parquet"

REG_MODEL_PATH = MODELS_DIR / "regression" / "price_reg.pkl"
REG_COLS_PATH = MODELS_DIR / "regression" / "feature_columns.json"

BOOK_MODEL_PATH = MODELS_DIR / "booking" / "booking_clf.pkl"

CALENDAR_PATH_1 = DATA_DIR / "calendar.csv"
CALENDAR_PATH_2 = PROCESSED_DIR / "calendar.csv"

calendar_df: Optional[pd.DataFrame] = None
daily_comp_median: Dict[str, float] = {}
daily_avail_density: Dict[str, float] = {}



# ---------------- App ----------------
app = FastAPI(title="Seattle Pricing Helper API", version="1.0")

# CORS: allow Next.js dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Load artifacts (startup) ----------------
features_df: Optional[pd.DataFrame] = None
reg_model = None
reg_feature_cols: list[str] = []
booking_model = None


def _load_everything():
    global features_df, reg_model, reg_feature_cols, booking_model

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing features parquet: {FEATURES_PATH}")
    features_df = pd.read_parquet(FEATURES_PATH)

    if not REG_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing regression model: {REG_MODEL_PATH}")
    reg_model = joblib.load(REG_MODEL_PATH)

    if not REG_COLS_PATH.exists():
        raise FileNotFoundError(f"Missing feature columns json: {REG_COLS_PATH}")
    import json
    with REG_COLS_PATH.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    reg_feature_cols = obj.get("all") or (obj.get("numeric", []) + obj.get("categorical", []))

    if BOOK_MODEL_PATH.exists():
        booking_model = joblib.load(BOOK_MODEL_PATH)
    else:
        booking_model = None

        # ---- Load calendar & precompute competitor stats (for booking) ----
    global calendar_df, daily_comp_median, daily_avail_density

    cal_path = CALENDAR_PATH_1 if CALENDAR_PATH_1.exists() else CALENDAR_PATH_2
    if cal_path.exists():
        calendar_df = pd.read_csv(cal_path)

        # normalize date
        calendar_df["date"] = pd.to_datetime(calendar_df["date"]).dt.strftime("%Y-%m-%d")

        # normalize price -> float
        if "price" in calendar_df.columns:
            calendar_df["price_num"] = (
                calendar_df["price"].astype(str).str.replace(r"[$,]", "", regex=True)
            )
            calendar_df["price_num"] = pd.to_numeric(calendar_df["price_num"], errors="coerce")
        else:
            calendar_df["price_num"] = np.nan

        # availability density: available == 't'
        if "available" in calendar_df.columns:
            calendar_df["available_norm"] = calendar_df["available"].astype(str).str.lower().str.strip()
            avail_rate = calendar_df.groupby("date")["available_norm"].apply(lambda s: (s == "t").mean())
            daily_avail_density = avail_rate.to_dict()
        else:
            daily_avail_density = {}

        # competitor median price per day (overall market median that day)
        med = calendar_df.groupby("date")["price_num"].median()
        daily_comp_median = med.dropna().to_dict()

    else:
        calendar_df = None
        daily_comp_median = {}
        daily_avail_density = {}



@app.on_event("startup")
def startup_event():
    _load_everything()


# ---------------- Helpers ----------------
def _apply_uplift(price: float, weekend_flag: bool, holiday_flag: bool) -> float:
    # Kamu bisa ubah nilainya sesuai kebijakan
    weekend_uplift = 0.10
    holiday_uplift = 0.20
    p = float(price)
    if weekend_flag:
        p *= (1.0 + weekend_uplift)
    if holiday_flag:
        p *= (1.0 + holiday_uplift)
    return float(p)


def _score_amenities(amenities: Optional[str]) -> int:
    if not amenities:
        return 0
    s = str(amenities)
    for ch in "[]{}":
        s = s.replace(ch, "")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return len(parts)


def _bin_accommodates(v: int) -> str:
    if v <= 1:
        return "1"
    elif v == 2:
        return "2"
    elif 3 <= v <= 4:
        return "3-4"
    else:
        return "5+"


def _predict_regression_price(row: pd.Series) -> float:
    # build 1-row DF with correct columns
    x = {}
    for col in reg_feature_cols:
        if col in row.index:
            x[col] = row[col]
        else:
            # fallback
            x[col] = np.nan
    X = pd.DataFrame([x], columns=reg_feature_cols)
    pred = float(reg_model.predict(X)[0])
    return pred

def _season_from_date(dt: pd.Timestamp) -> str:
    m = int(dt.month)
    # simple heuristic (boleh kamu ubah)
    if m in (6, 7, 8, 12):
        return "peak"
    if m in (1, 2):
        return "low"
    return "mid"


def _price_bucket_from_comp(price: float, comp_median: float) -> str:
    # bucket relative to competitor median that day
    if comp_median is None or np.isnan(comp_median) or comp_median <= 0:
        return "UNK"
    delta = (price - comp_median) / comp_median
    # same style as your static buckets
    if delta <= -0.25:
        return "<=-25%"
    if delta <= -0.15:
        return "-25..-15%"
    if delta <= -0.05:
        return "-15..-5%"
    if delta <= 0.05:
        return "-5..+5%"
    if delta <= 0.15:
        return "+5..+15%"
    if delta <= 0.25:
        return "+15..+25%"
    return ">+25%"



# ---------------- Schemas ----------------
class RecommendByIndexRequest(BaseModel):
    row_index: int
    weekend_flag: bool = False
    holiday_flag: bool = False


class RecommendResponse(BaseModel):
    row_index: int
    listing_id: Optional[int] = None
    city: Optional[str] = None
    neighbourhood: Optional[str] = None
    peer_median_price: float
    regression_price: float
    final_price: float
    price_bucket_static: Optional[str] = None


class ListingFeaturesRequest(BaseModel):
    room_type: str
    property_type: Optional[str] = None
    accommodates: int
    bathrooms: Optional[float] = None
    amenities: Optional[str] = None
    minimum_nights: int = 1
    instant_bookable: bool = False
    review_scores_rating: Optional[float] = None
    number_of_reviews: Optional[int] = None
    host_is_superhost: bool = False
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    weekend_flag: bool = False
    holiday_flag: bool = False


class BookingWeekRequest(BaseModel):
    row_index: int
    start_date: str  # YYYY-MM-DD
    base_price: float
    holiday_flag: bool = False  # optional, default False



class BookingDayResult(BaseModel):
    date: str
    effective_price: float
    prob_booked_pct: float
    prob_vacant_pct: float


class BookingWeekResponse(BaseModel):
    row_index: int
    base_price: float
    results: List[BookingDayResult]


# ---------------- Endpoints ----------------
@app.get("/health")
def health():
    if features_df is None:
        raise HTTPException(status_code=500, detail="features_df not loaded")
    return {
        "status": "ok",
        "n_rows": int(len(features_df)),
        "booking_model_loaded": booking_model is not None,
    }


@app.post("/recommend_by_index", response_model=RecommendResponse)
def recommend_by_index(req: RecommendByIndexRequest):
    if features_df is None:
        raise HTTPException(status_code=500, detail="features_df not loaded")

    if req.row_index < 0 or req.row_index >= len(features_df):
        raise HTTPException(status_code=400, detail="row_index out of range")

    row = features_df.iloc[req.row_index]

    peer_median = float(row.get("peer_median_price", np.nan))
    if np.isnan(peer_median):
        peer_median = float(features_df["price_num"].median())

    reg_price = _predict_regression_price(row)

    base_price = 0.5 * peer_median + 0.5 * reg_price
    final_price = _apply_uplift(base_price, req.weekend_flag, req.holiday_flag)

    return RecommendResponse(
        row_index=req.row_index,
        listing_id=int(row["listing_id"]) if "listing_id" in row.index and pd.notna(row["listing_id"]) else None,
        city=str(row["city"]) if "city" in row.index and pd.notna(row["city"]) else None,
        neighbourhood=str(row["neighbourhood"]) if "neighbourhood" in row.index and pd.notna(row["neighbourhood"]) else None,
        peer_median_price=float(peer_median),
        regression_price=float(reg_price),
        final_price=float(final_price),
        price_bucket_static=str(row["PriceBucket_static"]) if "PriceBucket_static" in row.index and pd.notna(row["PriceBucket_static"]) else None,
    )


@app.post("/recommend_from_features", response_model=RecommendResponse)
def recommend_from_features(req: ListingFeaturesRequest):
    if features_df is None:
        raise HTTPException(status_code=500, detail="features_df not loaded")

    amenity_score = _score_amenities(req.amenities)
    accommodates_bin = _bin_accommodates(req.accommodates)

    # peer median from Seattle dataset
    peer_df = features_df.copy()
    if "room_type" in peer_df.columns:
        peer_df = peer_df[peer_df["room_type"] == req.room_type]
    if "accommodates_bin" in peer_df.columns:
        peer_df = peer_df[peer_df["accommodates_bin"] == accommodates_bin]

    if len(peer_df) > 0:
        peer_median = float(peer_df["price_num"].median())
    else:
        peer_median = float(features_df["price_num"].median())

    # build a pseudo row for regression
    pseudo = {
        "amenity_score": amenity_score,
        "bathrooms_float": float(req.bathrooms) if req.bathrooms is not None else np.nan,
        "minimum_nights": int(req.minimum_nights),
        "number_of_reviews": int(req.number_of_reviews or 0),
        "peer_median_price": float(peer_median),
        "latitude": float(req.latitude) if req.latitude is not None else float(features_df["latitude"].median()),
        "longitude": float(req.longitude) if req.longitude is not None else float(features_df["longitude"].median()),
        "accommodates": int(req.accommodates),
        "room_type": req.room_type,
        "property_type": req.property_type or "Unknown",
        "accommodates_bin": accommodates_bin,
        "instant_bookable": 1 if req.instant_bookable else 0,
        "host_is_superhost": 1 if req.host_is_superhost else 0,
    }
    X = pd.DataFrame([{c: pseudo.get(c, np.nan) for c in reg_feature_cols}], columns=reg_feature_cols)
    reg_price = float(reg_model.predict(X)[0])

    base_price = 0.5 * peer_median + 0.5 * reg_price
    final_price = _apply_uplift(base_price, req.weekend_flag, req.holiday_flag)

    return RecommendResponse(
        row_index=-1,
        listing_id=None,
        city="Seattle",
        neighbourhood=None,
        peer_median_price=float(peer_median),
        regression_price=float(reg_price),
        final_price=float(final_price),
        price_bucket_static=None,
    )


@app.post("/booking_week_by_index", response_model=BookingWeekResponse)
def booking_week_by_index(req: BookingWeekRequest):
    if features_df is None:
        raise HTTPException(status_code=500, detail="features_df not loaded")
    if booking_model is None:
        raise HTTPException(status_code=400, detail="booking model not available")

    if req.row_index < 0 or req.row_index >= len(features_df):
        raise HTTPException(status_code=400, detail="row_index out of range")

    row = features_df.iloc[req.row_index]
    start = pd.to_datetime(req.start_date)
    days = [start + pd.Timedelta(days=i) for i in range(7)]

    # listing attributes (fallback kalau NaN)
    minimum_nights = float(row.get("minimum_nights", 1) if pd.notna(row.get("minimum_nights", 1)) else 1)
    review_scores_rating = float(row.get("review_scores_rating", 0) if pd.notna(row.get("review_scores_rating", 0)) else 0)
    number_of_reviews = float(row.get("number_of_reviews", 0) if pd.notna(row.get("number_of_reviews", 0)) else 0)
    room_type = str(row.get("room_type", "UNK"))

    results = []
    for d in days:
        date_str = d.strftime("%Y-%m-%d")
        dow = int(d.dayofweek)           # 0=Mon ... 6=Sun
        is_weekend = 1 if dow >= 5 else 0

        # competitor stats for that day (fallbacks)
        comp_median = daily_comp_median.get(date_str, float(features_df["price_num"].median()))
        avail_density = daily_avail_density.get(date_str, 0.5)

        feat = {
            # REQUIRED by your model (from error logs)
            "room_type": room_type,
            "effective_price": float(req.base_price),
            "competitor_median_price_that_day": float(comp_median),
            "competitor_availability_density": float(avail_density),
            "price_bucket": _price_bucket_from_comp(float(req.base_price), float(comp_median)),
            "season": _season_from_date(d),
            "is_holiday": 1 if req.holiday_flag else 0,

            # NEW missing cols from latest error
            "minimum_nights": float(minimum_nights),
            "review_scores_rating": float(review_scores_rating),
            "number_of_reviews": float(number_of_reviews),
            "day_of_week": int(dow),
            "is_weekend": int(is_weekend),
        }

        Xb = pd.DataFrame([feat])

        try:
            proba = float(booking_model.predict_proba(Xb)[0, 1])
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Booking feature mismatch still exists. Error: {e}. Sent columns: {list(Xb.columns)}",
            )

        booked_pct = proba * 100.0
        results.append(
            BookingDayResult(
                date=date_str,
                effective_price=float(req.base_price),
                prob_booked_pct=float(booked_pct),
                prob_vacant_pct=float(100.0 - booked_pct),
            )
        )

    return BookingWeekResponse(row_index=req.row_index, base_price=float(req.base_price), results=results)
