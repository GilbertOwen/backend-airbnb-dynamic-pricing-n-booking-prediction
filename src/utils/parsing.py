import re, pandas as pd, numpy as np
AMENITY_KEYS = ["wifi","air conditioning","kitchen","washer","workspace","pool"]

def parse_bathrooms_to_float(x):
    if pd.isna(x): return pd.NA
    m = re.search(r"([0-9]+(\.[0-9]+)?)", str(x).lower()); return float(m.group(1)) if m else pd.NA

def amenity_score_from_string(s):
    if pd.isna(s): return 0
    s = str(s).lower(); return sum(1 for k in AMENITY_KEYS if k in s)

def price_to_float(s):
    if pd.isna(s): return np.nan
    ss = re.sub(r"[^0-9.]", "", str(s)); return float(ss) if ss else np.nan

def to_bool01(series):
    mp={"true":1,"t":1,"yes":1,"y":1,"1":1,"false":0,"f":0,"no":0,"n":0,"0":0}
    return series.map(lambda x: (pd.NA if pd.isna(x) else mp.get(str(x).strip().lower(), pd.NA))).astype("Int64")
