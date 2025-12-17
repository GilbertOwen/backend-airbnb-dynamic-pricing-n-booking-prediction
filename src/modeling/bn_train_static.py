# src/modeling/bn_train_static.py
import pandas as pd, pickle
from ..utils.paths import DATA_PROCESSED, MODELS_BN
from ..utils import bins as B

# Kompatibel berbagai versi pgmpy
try:
    from pgmpy.models import BayesianNetwork as BNClass
except Exception:
    from pgmpy.models import BayesianModel as BNClass
from pgmpy.estimators import MaximumLikelihoodEstimator

TARGET = "PriceBucket_static"

def _bin_col(df):
    # Binning untuk stabilitas (diskrit)
    if "review_scores_rating" in df:
        df["rating_bin"]  = pd.cut(df["review_scores_rating"], B.REVIEW_SCORE_BINS, labels=B.REVIEW_SCORE_LABELS)
    if "number_of_reviews" in df:
        df["reviews_bin"] = pd.cut(df["number_of_reviews"],     B.REVIEWS_COUNT_BINS, labels=B.REVIEWS_COUNT_LABELS)
    if "amenity_score" in df:
        df["amenity_bin"] = pd.cut(df["amenity_score"], [-1,0,2,99], labels=["none","1-2","3+"])
    if "bathrooms_float" in df:
        df["bathrooms_bin"] = pd.cut(df["bathrooms_float"], [0,1,2,3,99], labels=["1","1-2","2-3","3+"])
    if "minimum_nights" in df:
        df["minnights_bin"] = pd.cut(df["minimum_nights"], [0,1,3,7,9999], labels=["1","2-3","4-7","8+"])

def _to_discrete(df, cols):
    """
    Jadikan semua kolom kategorikal untuk BN:
    - cast ke object dulu (aman untuk Int64/boolean)
    - isi NaN -> "UNK"
    - cast ke str
    """
    for c in cols:
        if c not in df.columns:
            continue
        df[c] = df[c].astype("object")
        df.loc[:, c] = df[c].where(pd.notna(df[c]), "UNK").astype(str)

def main():
    df = pd.read_parquet(DATA_PROCESSED / "features_listings_with_peer.parquet").copy()
    if TARGET not in df:
        raise ValueError(f"{TARGET} tidak ada. Jalankan build_peer_baseline lebih dulu.")

    # pastikan target ada
    df = df.dropna(subset=[TARGET]).copy()

    # bikin kolom bin bantu
    _bin_col(df)

    parents_all = [
        "room_type","property_type","accommodates_bin",
        "amenity_bin","bathrooms_bin","minnights_bin",
        "instant_bookable","rating_bin","reviews_bin","host_is_superhost"
    ]
    parents = [c for c in parents_all if c in df.columns]

    cols = [TARGET] + parents
    data = df[cols].copy()
    if data.empty:
        raise ValueError("Data kosong sebelum diskretisasi. Cek input parquet.")

    # diskretkan semua kolom (target & parents)
    _to_discrete(data, parents + [TARGET])

    # Struktur tetap: semua parent → TARGET
    edges = [(p, TARGET) for p in parents]

    model = BNClass(edges)
    model.fit(data, estimator=MaximumLikelihoodEstimator)

    MODELS_BN.mkdir(parents=True, exist_ok=True)
    with open(MODELS_BN / "bn_model.pkl","wb") as f:
        pickle.dump(model, f)
    (MODELS_BN / "bn_edges.txt").write_text("\n".join(f"{u}->{v}" for u,v in model.edges()))
    print(f"[OK] BN saved. Rows used: {len(data)}. Parents: {parents}")

if __name__ == "__main__":
    main()
