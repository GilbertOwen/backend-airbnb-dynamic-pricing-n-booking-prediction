from pathlib import Path
import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
BOOKING_DIR = MODELS_DIR / "booking"

FEATURES_PARQUET = PROCESSED_DIR / "booking_features.parquet"


def main():
    BOOKING_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(FEATURES_PARQUET)

    target = "booked_flag"

    # distribusi awal
    y_all = df[target].astype(int)
    print(">> Class distribution (overall):")
    print(y_all.value_counts())
    print(y_all.value_counts(normalize=True))

    # ============== PILIH FITUR ==============
    numeric_features = [
        "effective_price",
        "competitor_median_price_that_day",
        "competitor_availability_density",
        "review_scores_rating",
        "number_of_reviews",
        "minimum_nights",
        "is_weekend",
        "is_holiday",
    ]

    categorical_features = [
        "day_of_week",
        "season",
        "room_type",
        "price_bucket",
    ]

    drop_cols = numeric_features + categorical_features + [target]
    df = df.dropna(subset=drop_cols)

    # cek distribusi SETELAH dropna
    y = df[target].astype(int)
    print(">> Class distribution (after dropna):")
    print(y.value_counts())
    print(y.value_counts(normalize=True))

    X = df[numeric_features + categorical_features]

    stratify_arg = y if y.nunique() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_arg,
    )

    print(">> Class distribution (train):")
    print(y_train.value_counts())
    print(y_train.value_counts(normalize=True))

    print(">> Class distribution (test):")
    print(y_test.value_counts())
    print(y_test.value_counts(normalize=True))

    # ============== PREPROCESS & MODEL ==============
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                categorical_features,
            ),
        ]
    )

    clf = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        random_state=42,
    )

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", clf),
        ]
    )

    model.fit(X_train, y_train)

    # ============== EVALUASI ==============
    proba_test = model.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "roc_auc": np.nan,
        "avg_precision": np.nan,
    }

    if y_test.nunique() > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_test, proba_test))
        metrics["avg_precision"] = float(average_precision_score(y_test, proba_test))
    else:
        print("[WARN] Test set hanya punya satu kelas, ROC AUC & AP tidak dihitung.")

    print("[METRICS]", metrics)

    out_path = BOOKING_DIR / "booking_clf.pkl"
    joblib.dump(model, out_path)
    print(f"[INFO] Saved booking model to {out_path}")


if __name__ == "__main__":
    main()
