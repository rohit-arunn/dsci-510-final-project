from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import zscore
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = PROCESSED_DIR / "final_dataset.csv"

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Could not find processed dataset: {INPUT_FILE}")


def save_text(path: Path, text: str):
    path.write_text(text, encoding="utf-8")


def save_figure(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    rename_map = {
        "number_of_reviews": "number_of_reviews",
        "number of reviews": "number_of_reviews",
        "source": "source",
        "title": "title",
        "price": "price",
        "rating": "rating",
    }
    df = df.rename(columns={c: rename_map.get(c, c) for c in df.columns})

    required = ["title", "price", "rating", "number_of_reviews", "source"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s) in final dataset: {missing}")

    df["title"] = df["title"].astype(str).str.strip()
    df["source"] = df["source"].astype(str).str.strip()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["number_of_reviews"] = pd.to_numeric(df["number_of_reviews"], errors="coerce")

    df = df.dropna(subset=["title", "price", "rating"]).reset_index(drop=True)

    df = df[(df["price"] > 0) & (df["rating"] > 0) & (df["rating"] <= 5)].reset_index(drop=True)

    df["number_of_reviews"] = df["number_of_reviews"].fillna(0)

    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df = df[(df["price"] >= lower) & (df["price"] <= upper)].reset_index(drop=True)

    df["log_reviews"] = np.log1p(df["number_of_reviews"])
    df["log_price"] = np.log(df["price"])
    df["rating_sq"] = df["rating"] ** 2
    df["interaction"] = df["rating"] * df["log_reviews"]
    df["source"] = df["source"].astype(str)

    return df

def model_summary_text(model, title: str) -> str:
    lines = []
    lines.append(f"{title}")
    lines.append("=" * len(title))
    lines.append("")
    lines.append(f"Observations: {int(model.nobs)}")
    lines.append(f"R-squared: {model.rsquared:.4f}")
    lines.append(f"Adj. R-squared: {model.rsquared_adj:.4f}")
    lines.append(f"AIC: {model.aic:.4f}")
    lines.append(f"BIC: {model.bic:.4f}")
    lines.append("")
    lines.append("Coefficients:")
    for name, coef in model.params.items():
        pval = model.pvalues.get(name, np.nan)
        stderr = model.bse.get(name, np.nan)
        lines.append(f"  {name:20s} coef={coef: .6f}  std err={stderr: .6f}  p-value={pval: .6f}")
    lines.append("")
    lines.append("Interpretation notes:")
    lines.append("  - A positive coefficient means the variable is associated with higher price.")
    lines.append("  - A statistically small p-value suggests the coefficient is unlikely to be zero.")
    return "\n".join(lines)


def save_model_output(path: Path, model, title: str):
    txt = model_summary_text(model, title)
    txt += "\n\nFull statsmodels summary:\n"
    txt += "-" * 80 + "\n"
    txt += str(model.summary())
    save_text(path, txt)



df = pd.read_csv(INPUT_FILE)
df = clean_numeric(df)

exploration_txt = []
exploration_txt.append("Basic Dataset Exploration")
exploration_txt.append("=" * 26)
exploration_txt.append("")
exploration_txt.append(f"Rows: {len(df)}")
exploration_txt.append(f"Columns: {', '.join(df.columns)}")
exploration_txt.append("")
exploration_txt.append("Missing values:")
exploration_txt.append(df.isnull().sum().to_string())
exploration_txt.append("")
exploration_txt.append("Descriptive statistics:")
exploration_txt.append(df[["price", "rating", "number_of_reviews", "log_reviews"]].describe().to_string())
exploration_txt.append("")
exploration_txt.append("Source counts:")
exploration_txt.append(df["source"].value_counts().to_string())
save_text(RESULTS_DIR / "01_basic_exploration.txt", "\n".join(exploration_txt))


sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="rating", y="price", hue="source", alpha=0.7)
plt.title("Price vs Rating")
plt.xlabel("Rating")
plt.ylabel("Price")
save_figure(RESULTS_DIR / "02_price_vs_rating.png")

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="number_of_reviews", y="price", hue="source", alpha=0.7)
plt.title("Price vs Review Count")
plt.xlabel("Number of Reviews")
plt.ylabel("Price")
save_figure(RESULTS_DIR / "03_price_vs_reviews.png")

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="log_reviews", y="price", hue="source", alpha=0.7)
plt.title("Price vs Log(Reviews)")
plt.xlabel("Log(1 + Reviews)")
plt.ylabel("Price")
save_figure(RESULTS_DIR / "04_price_vs_log_reviews.png")

plt.figure(figsize=(8, 5))
sns.regplot(data=df, x="rating", y="price", scatter_kws={"alpha": 0.5}, line_kws={"color": "red"})
plt.title("Price vs Rating with Linear Trend")
plt.xlabel("Rating")
plt.ylabel("Price")
save_figure(RESULTS_DIR / "05_price_vs_rating_trend.png")

model_1 = smf.ols("price ~ rating + log_reviews", data=df).fit(cov_type="HC3")
save_model_output(RESULTS_DIR / "06_regression_model_1_price_rating_reviews.txt", model_1,
                  "Regression Model 1: price ~ rating + log_reviews")

model_2 = smf.ols("price ~ rating + log_reviews + interaction", data=df).fit(cov_type="HC3")
save_model_output(RESULTS_DIR / "07_regression_model_2_interaction.txt", model_2,
                  "Regression Model 2: price ~ rating + log_reviews + interaction")


model_3 = smf.ols("price ~ rating + rating_sq + log_reviews", data=df).fit(cov_type="HC3")
save_model_output(RESULTS_DIR / "08_regression_model_3_nonlinear_rating.txt", model_3,
                  "Regression Model 3: price ~ rating + rating_sq + log_reviews")


model_4 = smf.quantreg("price ~ rating + log_reviews", data=df).fit(q=0.5)
qtxt = []
qtxt.append("Quantile Regression (Median / q=0.5)")
qtxt.append("=" * 39)
qtxt.append("")
qtxt.append(f"Observations: {int(model_4.nobs)}")
qtxt.append("")
qtxt.append("Coefficients:")
for name, coef in model_4.params.items():
    pval = model_4.pvalues.get(name, np.nan)
    linestr = f"  {name:20s} coef={coef: .6f}  p-value={pval: .6f}"
    qtxt.append(linestr)
qtxt.append("")
qtxt.append("Full statsmodels summary:")
qtxt.append("-" * 80)
qtxt.append(str(model_4.summary()))
save_text(RESULTS_DIR / "09_quantile_regression_median.txt", "\n".join(qtxt))


source_stats = df.groupby("source").agg(
    count=("price", "size"),
    mean_price=("price", "mean"),
    median_price=("price", "median"),
    mean_rating=("rating", "mean"),
    median_rating=("rating", "median"),
    mean_reviews=("number_of_reviews", "mean"),
    median_reviews=("number_of_reviews", "median")
).reset_index()
source_stats.to_string(index=False)
save_text(RESULTS_DIR / "10_source_summary.txt", "Source-Level Summary\n" + "=" * 21 + "\n\n" + source_stats.to_string(index=False))

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="source", y="price")
plt.title("Price Distribution by Source")
plt.xlabel("Source")
plt.ylabel("Price")
save_figure(RESULTS_DIR / "11_price_by_source_boxplot.png")

model_5 = smf.ols("price ~ rating + log_reviews + C(source)", data=df).fit(cov_type="HC3")
save_model_output(RESULTS_DIR / "12_regression_model_4_source_control.txt", model_5,
                  "Regression Model 4: price ~ rating + log_reviews + C(source)")


matched_rows = []
work = df[["title", "price", "rating", "log_reviews", "number_of_reviews", "source"]].copy()
work = work.sort_values(["source", "price"]).reset_index(drop=True)

for src, g in work.groupby("source"):
    g = g.dropna(subset=["price", "rating", "log_reviews"]).copy()
    if len(g) < 4:
        continue
    g = g.reset_index(drop=True)
    X = g[["log_reviews"]].to_numpy()
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean")
    nn.fit(X)
    distances, indices = nn.kneighbors(X)

    for i in range(len(g)):
        j = indices[i, 1]
        row_a = g.iloc[i]
        row_b = g.iloc[j]
        if abs(row_a["log_reviews"] - row_b["log_reviews"]) <= 0.20:
            matched_rows.append({
                "source": src,
                "title_a": row_a["title"],
                "title_b": row_b["title"],
                "price_a": row_a["price"],
                "price_b": row_b["price"],
                "rating_a": row_a["rating"],
                "rating_b": row_b["rating"],
                "review_count_a": row_a["number_of_reviews"],
                "review_count_b": row_b["number_of_reviews"],
                "price_diff": row_a["price"] - row_b["price"],
                "rating_diff": row_a["rating"] - row_b["rating"],
                "same_direction": np.sign(row_a["price"] - row_b["price"]) == np.sign(row_a["rating"] - row_b["rating"])
            })

matched_df = pd.DataFrame(matched_rows)
if len(matched_df) > 0:
    matched_summary = []
    matched_summary.append("Matched Comparison on Similar Review Volume")
    matched_summary.append("=" * 43)
    matched_summary.append("")
    matched_summary.append(f"Number of matched pairs: {len(matched_df)}")
    matched_summary.append(f"Share of pairs where rating and price move in the same direction: {matched_df['same_direction'].mean():.4f}")
    matched_summary.append(f"Average price difference: {matched_df['price_diff'].mean():.4f}")
    matched_summary.append(f"Average rating difference: {matched_df['rating_diff'].mean():.4f}")
    matched_summary.append("")
    matched_summary.append("Source-wise matched comparison summary:")
    matched_summary.append(matched_df.groupby("source")["same_direction"].mean().to_string())
    save_text(RESULTS_DIR / "13_matched_comparison_summary.txt", "\n".join(matched_summary))

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=matched_df, x="rating_diff", y="price_diff", hue="source", alpha=0.7)
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.axvline(0, color="gray", linestyle="--", linewidth=1)
    plt.title("Matched Comparison: Rating Difference vs Price Difference")
    plt.xlabel("Rating Difference")
    plt.ylabel("Price Difference")
    save_figure(RESULTS_DIR / "14_matched_comparison_scatter.png")
else:
    save_text(
        RESULTS_DIR / "13_matched_comparison_summary.txt",
        "Matched Comparison on Similar Review Volume\n" + "=" * 43 + "\n\nNot enough matched pairs were found to compute a meaningful matched comparison."
    )


summary_lines = []
summary_lines.append("Final Analysis Summary")
summary_lines.append("=" * 22)
summary_lines.append("")
summary_lines.append(f"Final cleaned rows used in analysis: {len(df)}")
summary_lines.append("")
summary_lines.append("Key data shapes:")
summary_lines.append(f"  Amazon/Flipkart combined dataset columns: {', '.join(df.columns)}")
summary_lines.append("")
summary_lines.append("Model highlights:")
summary_lines.append(f"  Model 1 R-squared: {model_1.rsquared:.4f}")
summary_lines.append(f"  Model 2 R-squared: {model_2.rsquared:.4f}")
summary_lines.append(f"  Model 3 R-squared: {model_3.rsquared:.4f}")
summary_lines.append(f"  Model 4 (source control) R-squared: {model_5.rsquared:.4f}")
summary_lines.append("")
summary_lines.append("Saved files:")
for p in sorted(RESULTS_DIR.glob("*")):
    summary_lines.append(f"  - {p.name}")

save_text(RESULTS_DIR / "00_final_summary.txt", "\n".join(summary_lines))

print("Analysis complete.")
print(f"Results saved in: {RESULTS_DIR}")
print(f"Final cleaned dataset used: {INPUT_FILE}")
print("Key result files:")
for p in sorted(RESULTS_DIR.glob("*.txt")):
    print(f"  {p.name}")
