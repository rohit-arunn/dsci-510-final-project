from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


amazon_path = None
flipkart_path = None

for candidate in [
    PROCESSED_DIR / "amazon_clean.csv",
    DATA_DIR / "amazon_clean.csv",
    RAW_DIR / "amazon_clean.csv",
]:
    if candidate.exists():
        amazon_path = candidate
        break

for candidate in [
    PROCESSED_DIR / "flipkart_clean.csv",
    DATA_DIR / "flipkart_clean.csv",
    RAW_DIR / "flipkart_clean.csv",
]:
    if candidate.exists():
        flipkart_path = candidate
        break

if amazon_path is None:
    raise FileNotFoundError("Could not find amazon_clean.csv in data/, data/raw/, or data/processed/")

if flipkart_path is None:
    raise FileNotFoundError("Could not find flipkart_clean.csv in data/, data/raw/, or data/processed/")

print(f"Reading Amazon data from: {amazon_path}")
print(f"Reading Flipkart data from: {flipkart_path}")


amazon_df = pd.read_csv(amazon_path)
flipkart_df = pd.read_csv(flipkart_path)


flipkart_df = flipkart_df.rename(columns={
    "Model": "title",
    "Average Rating": "rating",
    "Number of Ratings": "number_of_reviews",
    "Maximum Retail Price": "price",
    "Source": "source"
})


amazon_df = amazon_df[[
    "title",
    "price",
    "rating",
    "number_of_reviews",
    "source"
]].copy()

flipkart_df = flipkart_df[[
    "title",
    "price",
    "rating",
    "number_of_reviews",
    "source"
]].copy()


amazon_df["price"] = pd.to_numeric(amazon_df["price"], errors="coerce")
amazon_df["rating"] = pd.to_numeric(amazon_df["rating"], errors="coerce")
amazon_df["number_of_reviews"] = pd.to_numeric(amazon_df["number_of_reviews"], errors="coerce")

flipkart_df["price"] = pd.to_numeric(flipkart_df["price"], errors="coerce")
flipkart_df["rating"] = pd.to_numeric(flipkart_df["rating"], errors="coerce")
flipkart_df["number_of_reviews"] = pd.to_numeric(flipkart_df["number_of_reviews"], errors="coerce")

amazon_df["source"] = amazon_df["source"].fillna("Amazon")
flipkart_df["source"] = flipkart_df["source"].fillna("Flipkart")


combined_df = pd.concat([amazon_df, flipkart_df], ignore_index=True)

combined_df = combined_df.dropna(subset=["title", "price", "rating"]).reset_index(drop=True)

combined_df = combined_df.drop_duplicates(subset=["title", "price", "source"]).reset_index(drop=True)


output_path = PROCESSED_DIR / "final_dataset.csv"
combined_df.to_csv(output_path, index=False)

print(f"Saved {len(combined_df)} rows to {output_path}")