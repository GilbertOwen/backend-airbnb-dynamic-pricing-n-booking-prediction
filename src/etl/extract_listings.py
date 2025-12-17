import argparse, re, pandas as pd
from ..utils.parsing import to_bool01

def norm(s): return re.sub(r"[^a-z0-9]","",str(s).strip().lower())
def find_column(df,cands):
    nm={norm(c):c for c in df.columns}
    for cand in cands:
        k=norm(cand); 
        if k in nm: return nm[k]
    for c in df.columns:
        if norm(c) in [norm(x) for x in cands]: return c
    return None

def main(args):
    df = pd.read_excel(args.input, sheet_name=0) if args.input.lower().endswith(".xlsx") else pd.read_csv(args.input)
    REQUIRED = {
        "room_type":["room_type"],
        "accommodates":["accommodates"],
        "amenities":["amenities"],
        "latitude":["latitude"],
        "longitude":["longitude"],
        "minimum_nights":["minimum_nights"],
        "instant_bookable":["instant_bookable"],
        "review_scores_rating":["review_scores_rating"],
        "number_of_reviews":["number_of_reviews"],
        "host_is_superhost":["host_is_superhost"],
        "price":["price","listing_price"]
    }
    OPTIONAL = {
        "property_type":["property_type"],
        "bedrooms":["bedrooms"],
        "beds":["beds"],
        "bathrooms_text":["bathrooms_text","bathrooms"],
        "last_scraped":["last_scraped"]
    }
    sel,miss={},[]
    for out,cands in REQUIRED.items():
        col=find_column(df,cands); (miss.append(out) if col is None else sel.setdefault(out, df[col]))
    for out,cands in OPTIONAL.items():
        col=find_column(df,cands); 
        if col is not None: sel[out]=df[col]

    if "instant_bookable" in sel: sel["instant_bookable"]=to_bool01(sel["instant_bookable"])
    if "host_is_superhost" in sel: sel["host_is_superhost"]=to_bool01(sel["host_is_superhost"])

    if miss: raise ValueError("Missing required: "+", ".join(miss))
    ORDER=["room_type","property_type","accommodates","bedrooms","beds","bathrooms_text",
           "amenities","latitude","longitude","minimum_nights","instant_bookable",
           "review_scores_rating","number_of_reviews","host_is_superhost","price","last_scraped"]
    cols=[c for c in ORDER if c in sel]
    pd.DataFrame(sel)[cols].to_csv(args.output,index=False)
    print("[OK]",args.output)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="data/processed/listings_selected.csv")
    main(ap.parse_args())
