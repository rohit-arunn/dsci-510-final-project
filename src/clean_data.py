from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

AMAZON_OUT = PROC_DIR / "amazon_clean.csv"
FLIPKART_OUT = PROC_DIR / "flipkart_clean.csv"


def first_existing_path(*candidates: Path) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find any of these files:\n"
        + "\n".join(str(p) for p in candidates)
    )


def pick_column(df: pd.DataFrame, *names: str):
    for name in names:
        if name in df.columns:
            return name
    return None


def outlier_masks(series: pd.Series, z_thresh: float = 3.0):
    """
    Returns:
        outlier_mask, iqr_mask, z_mask, stats_dict
    """
    s = series.dropna()

    if s.empty:
        empty_mask = pd.Series(False, index=series.index)
        return empty_mask, empty_mask, empty_mask, {}

    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower_iqr = q1 - 1.5 * iqr
    upper_iqr = q3 + 1.5 * iqr

    mean = s.mean()
    std = s.std(ddof=0)

    if std == 0 or pd.isna(std):
        z = pd.Series(0, index=series.index)
    else:
        z = (series - mean) / std

    iqr_mask = series.notna() & ((series < lower_iqr) | (series > upper_iqr))
    z_mask = series.notna() & (z.abs() > z_thresh)
    outlier_mask = iqr_mask | z_mask

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_iqr": lower_iqr,
        "upper_iqr": upper_iqr,
        "mean": mean,
        "std": std,
        "z_thresh": z_thresh,
    }

    return outlier_mask, iqr_mask, z_mask, stats


def print_null_summary(df: pd.DataFrame, cols):
    total = len(df)
    null_counts = df[cols].isnull().sum()
    null_percent = (null_counts / total * 100).round(2)

    summary = pd.DataFrame({
        "column": cols,
        "null_count": null_counts.values,
        "null_percent": null_percent.values
    })

    print(summary.to_string(index=False))

    if summary["null_count"].sum() > 0:
        print("\nRows with missing required values:")
        print(df[df[cols].isnull().any(axis=1)][cols].reset_index(drop=True).head(20).to_string(index=False))



amazon_input = first_existing_path(
    RAW_DIR / "amazon_raw.csv",
    DATA_DIR / "amazon_raw.csv"
)

print(f"Reading Amazon raw data from: {amazon_input}")
df = pd.read_csv(amazon_input)

if "asin" not in df.columns:
    raise KeyError("Amazon file must contain an 'asin' column.")

total = len(df)
unique_asins = df["asin"].nunique(dropna=True)
dup_mask = df["asin"].duplicated(keep=False)
dup_count = dup_mask.sum()

print("\nAmazon duplicate check")
print(f"Total rows: {total}")
print(f"Unique ASINs (excluding NaN): {unique_asins}")
print(f"Rows involved in duplicates: {dup_count}")

if dup_count:
    dup_summary = df.loc[dup_mask, "asin"].value_counts()
    print("\nDuplicate ASIN summary:")
    print(dup_summary.to_string())

    print("\nDuplicate rows:")
    print(df[dup_mask].sort_values("asin").reset_index(drop=True).head(30).to_string(index=False))
else:
    print("No duplicate ASINs found.")

prev_count = len(df)
df = df.drop_duplicates(subset="asin", keep="first").reset_index(drop=True)
print(f"Dropped {prev_count - len(df)} duplicate rows; new row count: {len(df)}")

# Null check for required columns
amazon_price_col = pick_column(df, "price", "Price")
amazon_rating_col = pick_column(df, "rating", "Rating")

required_amazon = ["title", amazon_price_col, amazon_rating_col]
if None in required_amazon:
    missing = []
    if "title" not in df.columns:
        missing.append("title")
    if amazon_price_col is None:
        missing.append("price/Price")
    if amazon_rating_col is None:
        missing.append("rating/Rating")
    raise KeyError(f"Required Amazon column(s) missing: {missing}")

print("\nAmazon null summary for required columns")
print_null_summary(df, ["title", amazon_price_col, amazon_rating_col])

prev = len(df)
df = df.dropna(subset=["title", amazon_price_col, amazon_rating_col]).reset_index(drop=True)
print(f"\nDropped {prev - len(df)} rows with missing title/price/rating; new row count: {len(df)}")

df["title"] = df["title"].astype(str).str.strip()
df[amazon_price_col] = pd.to_numeric(df[amazon_price_col], errors="coerce")
df[amazon_rating_col] = pd.to_numeric(df[amazon_rating_col], errors="coerce")

prev = len(df)
df = df.dropna(subset=["title", amazon_price_col, amazon_rating_col]).reset_index(drop=True)
print(f"Dropped {prev - len(df)} rows after numeric conversion; new row count: {len(df)}")

s = df[amazon_price_col]
outlier_mask, iqr_mask, z_mask, stats = outlier_masks(s, z_thresh=3.0)

if stats:
    print("\nAmazon price outlier stats")
    print(f"IQR range: [{stats['lower_iqr']:.2f}, {stats['upper_iqr']:.2f}]  (IQR={stats['iqr']:.2f})")
    print(f"Z-score threshold: ±{stats['z_thresh']}")
    print(f"Total rows: {len(df)}")
    print(f"IQR outliers: {iqr_mask.sum()}, Z outliers: {z_mask.sum()}, Either: {outlier_mask.sum()}")

    if outlier_mask.sum() > 0:
        print("\nSample Amazon outliers:")
        print(
            df[outlier_mask]
            .sort_values(by=amazon_price_col, ascending=False)
            .reset_index(drop=True)
            .head(20)
            .to_string(index=False)
        )

prev = len(df)
df = df[~outlier_mask].reset_index(drop=True)
print(f"\nRemoved {prev - len(df)} Amazon outlier rows; new row count: {len(df)}")

df.to_csv(AMAZON_OUT, index=False)
print(f"Saved Amazon cleaned data to: {AMAZON_OUT}")


flipkart_input = first_existing_path(
    RAW_DIR / "flipkart_headphones.csv",
    DATA_DIR / "flipkart_headphones.csv"
)

print(f"\nReading Flipkart raw data from: {flipkart_input}")
df_flip = pd.read_csv(flipkart_input)

required_flipkart = [
    "Model",
    "Average Rating",
    "Number of Ratings",
    "Selling Price",
    "Maximum Retail Price"
]

missing_fk = [c for c in required_flipkart if c not in df_flip.columns]
if missing_fk:
    raise KeyError(f"Flipkart file is missing required column(s): {missing_fk}")

df_flip["Selling Price"] = pd.to_numeric(df_flip["Selling Price"], errors="coerce") / 81.35
df_flip["Maximum Retail Price"] = pd.to_numeric(df_flip["Maximum Retail Price"], errors="coerce") / 81.35

df_flip["Average Rating"] = pd.to_numeric(df_flip["Average Rating"], errors="coerce")
df_flip["Number of Ratings"] = (
    df_flip["Number of Ratings"]
    .astype(str)
    .str.replace(",", "", regex=False)
)
df_flip["Number of Ratings"] = pd.to_numeric(df_flip["Number of Ratings"], errors="coerce")

price_col_fk = "Maximum Retail Price"
s = df_flip[price_col_fk]
outlier_mask_fk, iqr_mask_fk, z_mask_fk, stats_fk = outlier_masks(s, z_thresh=3.0)

if stats_fk:
    print("\nFlipkart MRP outlier stats")
    print(f"IQR range: [{stats_fk['lower_iqr']:.4f}, {stats_fk['upper_iqr']:.4f}]  (IQR={stats_fk['iqr']:.4f})")
    print(f"Z-score threshold: ±{stats_fk['z_thresh']}")
    print(f"Total rows: {len(df_flip)}")
    print(f"IQR outliers: {iqr_mask_fk.sum()}, Z outliers: {z_mask_fk.sum()}, Either: {outlier_mask_fk.sum()}")

    if outlier_mask_fk.sum() > 0:
        print("\nSample Flipkart outliers:")
        print(
            df_flip[outlier_mask_fk]
            .sort_values(by=price_col_fk, ascending=False)
            .reset_index(drop=True)
            .head(20)
            .to_string(index=False)
        )

prev = len(df_flip)
df_flip = df_flip[~outlier_mask_fk].reset_index(drop=True)
print(f"\nRemoved {prev - len(df_flip)} Flipkart outlier rows; new row count: {len(df_flip)}")

df_flip["Source"] = "Flipkart"

df_flip.to_csv(FLIPKART_OUT, index=False)
print(f"Saved Flipkart cleaned data to: {FLIPKART_OUT}")