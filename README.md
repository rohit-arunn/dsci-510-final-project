# README.md

## Project Title  
Analysis of the Relationship Between Product Ratings, Review Volume, and Pricing in E-commerce

---

## Overview  

This project investigates whether product ratings and review counts influence product pricing in e-commerce platforms. The analysis is performed using a combination of scraped data (Amazon) and an external dataset (Flipkart). The data is cleaned, integrated, and analyzed using statistical modeling and visualization techniques to understand pricing behavior.

The project is structured as a data pipeline with the following stages:
1. Data collection  
2. Data cleaning  
3. Data integration  
4. Data analysis and visualization  

---

## Installation  

### Step 1: Create a virtual environment (optional but recommended)

python -m venv venv
venv\Scripts\activate


### Step 2: Install required libraries

pip install -r requirements.txt


---

## Data Collection  

### Running the Data Extraction Script  

The data extraction script is located in the `src/` folder.

To run the script:


python src/get_data.py


This script:
- Scrapes product data from Amazon  
- Saves the raw dataset into the `data/raw/` or `data/` directory  

Output:
- Raw Amazon dataset (e.g., `amazon_raw.csv`)  

---

## Data Cleaning  

### Running the Cleaning Script  

python src/clean_data.py



This script performs the following:
- Removes duplicate entries (based on ASIN for Amazon)
- Handles missing values in critical fields (title, price, rating)
- Converts data types to numeric formats
- Removes outliers using IQR and z-score methods
- Converts Flipkart prices from INR to USD
- Standardizes column formats

Output:
- `amazon_clean.csv`  
- `flipkart_clean.csv`  

Both files are saved in the `data/` directory.

---

## Data Integration  

### Running the Integration Script  

python src/integrate_data.py



This script:
- Loads cleaned Amazon and Flipkart datasets  
- Standardizes column names  
- Selects common fields:
  - title  
  - price  
  - rating  
  - number_of_reviews  
  - source  
- Merges both datasets into a single DataFrame  

Output:
- `final_dataset.csv` stored in `data/processed/`

---

## Data Analysis and Visualization  

### Running the Analysis Script  

python src/analyze_visualize.py



This script performs:

### Statistical Analysis
- Multiple regression analysis  
- Interaction effect modeling  
- Non-linear regression  
- Quantile regression  
- Source-controlled regression  
- Matched comparison analysis  

### Visualization
- Price vs Rating scatter plot  
- Price vs Review Count scatter plot  
- Price vs Log(Reviews) plot  
- Regression trend visualization  
- Price distribution by source (boxplot)  
- Matched comparison scatter plot  

---

## Output  

All results are stored in the `results/` folder.

### Visual Outputs
- `.png` files for all plots

### Analytical Outputs
- `.txt` files containing:
  - regression summaries  
  - statistical outputs  
  - dataset summaries  

### Final Summary
- A consolidated text file summarizing all results for quick review  

---

## Key Variables Used  

| Variable | Description |
|--------|-------------|
| title | Product name |
| price | Product price (USD) |
| rating | Average product rating |
| number_of_reviews | Number of user reviews |
| source | Platform (Amazon or Flipkart) |

Derived variables:
- log_reviews  
- log_price  
- rating_sq  
- interaction  

---

## Reproducibility  

To reproduce the entire pipeline:

1. Install dependencies  
2. Run data collection:

