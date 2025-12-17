import pandas as pd, re, numpy as np
from ..utils.paths import DATA, DATA_PROCESSED

def main():
    for p in [DATA_PROCESSED/"listings_selected.csv", DATA/"listings_selected.csv"]:
        if p.exists():
            df = pd.read_csv(p); print("[using]", p); break
    else:
        raise FileNotFoundError("listings_selected.csv tidak ditemukan.")

    required = ["room_type","accommodates","amenities","latitude","longitude","minimum_nights",
                "instant_bookable","review_scores_rating","number_of_reviews","host_is_superhost","price"]
    missing = [c for c in required if c not in df.columns]
    print("missing_required:", missing)

    # parse price sample
    def price_to_float(s):
        ss = re.sub(r"[^0-9.]", "", str(s)); return float(ss) if ss else np.nan
    if "price" in df:
        pn = df["price"].map(price_to_float)
        print("price stats:", {"non_null": int(pn.notna().sum()), "min": float(np.nanmin(pn)) if pn.notna().any() else None,
                               "median": float(np.nanmedian(pn)) if pn.notna().any() else None, "max": float(np.nanmax(pn)) if pn.notna().any() else None})

if __name__=="__main__": main()
