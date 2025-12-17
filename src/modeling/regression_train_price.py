from pathlib import Path
import json
import inspect

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REG_DIR = MODELS_DIR / "regression"


def smape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / np.maximum(denom, 1e-8)
    return float(np.mean(diff))


def make_ohe() -> OneHotEncoder:
    """
    Buat OneHotEncoder yang kompatibel untuk sklearn lama & baru.
    """
    params = inspect.signature(OneHotEncoder).parameters
    if "sparse_output" in params:
        # sklearn >= 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        # sklearn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def main():
    features_path = PROCESSED_DIR / "features_listings_with_peer.parquet"
    if not features_path.exists():
        raise FileNotFoundError(
            f"features_listings_with_peer.parquet not found at {features_path}"
        )
    df = pd.read_parquet(features_path)
    print(f"[INFO] Loaded {len(df):,} rows from {features_path}")

    # buang baris tanpa target / peer_median
    df = df.dropna(subset=["price_num", "peer_median_price"])
    print(f"[INFO] After dropna on target & peer_median: {len(df):,} rows")

    # --- feature lists (versi final tanpa neighbourhood) ---
    numeric_features = [
        "amenity_score",
        "bathrooms_float",
        "minimum_nights",
        "number_of_reviews",
        "peer_median_price",
        "latitude",
        "longitude",
        "accommodates",
    ]

    categorical_features = [
        "room_type",
        "property_type",
        "accommodates_bin",
        "instant_bookable",
        "host_is_superhost",
    ]

    # keep only existing cols
    numeric_features = [c for c in numeric_features if c in df.columns]
    categorical_features = [c for c in categorical_features if c in df.columns]

    feature_cols = numeric_features + categorical_features
    print(f"[INFO] Using {len(feature_cols)} feature columns")

    X = df[feature_cols].copy()
    y = df["price_num"].astype(float)

    # --- train / test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- preprocessing ---
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", make_ohe(), categorical_features),
        ]
    )

    base_reg = HistGradientBoostingRegressor(
        random_state=42,
        max_depth=None,
        learning_rate=0.1,
        max_iter=300,
    )

    model = TransformedTargetRegressor(
        regressor=Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("regressor", base_reg),
            ]
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )

    model.fit(X_train, y_train)

    # --- evaluation ---
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    s = smape(y_test, y_pred)

    metrics = {"MAE": mae, "R2": r2, "SMAPE": s, "model": "HGB + log-target"}
    print("[METRICS]", metrics)

    # --- save model & feature list ---
    REG_DIR.mkdir(parents=True, exist_ok=True)
    model_path = REG_DIR / "price_reg.pkl"
    joblib.dump(model, model_path)

    cols_path = REG_DIR / "feature_columns.json"
    with cols_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "numeric": numeric_features,
                "categorical": categorical_features,
                "all": feature_cols,
            },
            f,
            indent=2,
        )

    print(f"[INFO] Saved regression model to {model_path}")
    print(f"[INFO] Saved feature column list to {cols_path}")


if __name__ == "__main__":
    main()
