# ==========================================
# CAR PRICE PREDICTION
# DATASET AUDIT
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "used_cars_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

print("Rows:", df.shape[0])

print("Columns:", df.shape[1])

print("\nColumn Names:")

print(df.columns.tolist())


# ==========================================
# 2. CHECK DATA TYPES
# ==========================================

print("\n========== DATA TYPES ==========")

print(df.dtypes)


# ==========================================
# 3. CHECK DUPLICATES
# ==========================================

print("\n========== DUPLICATES ==========")

print("Duplicate Rows:", df.duplicated().sum())


# ==========================================
# 4. CHECK ACTUAL MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())


# ==========================================
# 5. CHECK UNKNOWN VALUES
# ==========================================

print("\n========== UNKNOWN VALUES ==========")

unknown_values = [
    "Unknown",
    "–",
    "-",
    "not supported"
]

for column in df.select_dtypes(include=["object", "str"]).columns:

    values = df[column].astype(str).str.strip().str.lower()

    count = values.isin(
        [x.lower() for x in unknown_values]
    ).sum()

    if count > 0:

        print(column, ":", count)


# ==========================================
# 6. CHECK NUMERICAL STATISTICS
# ==========================================

print("\n========== NUMERICAL STATISTICS ==========")

print(df.describe())


# ==========================================
# 7. CHECK PRICE DISTRIBUTION
# ==========================================

print("\n========== PRICE DISTRIBUTION ==========")

print("Mean:", df["price"].mean())

print("Median:", df["price"].median())

print("Skewness:", df["price"].skew())

print("Log Skewness:", np.log1p(df["price"]).skew())


# ==========================================
# 8. PRICE OUTLIERS
# ==========================================

Q1 = df["price"].quantile(0.25)

Q3 = df["price"].quantile(0.75)

IQR = Q3 - Q1

upper_limit = Q3 + 1.5 * IQR

lower_limit = Q1 - 1.5 * IQR

outliers = df[
    (df["price"] < lower_limit) |
    (df["price"] > upper_limit)
]

print("\n========== PRICE OUTLIERS ==========")

print("Lower Limit:", lower_limit)

print("Upper Limit:", upper_limit)

print("Outlier Count:", len(outliers))


# ==========================================
# 9. PRICE HISTOGRAM
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    np.log1p(df["price"]),
    bins=40,
    kde=True
)

plt.title("Distribution of Car Prices (Log Scale)")

plt.xlabel("Log(1 + Car Price)")

plt.ylabel("Number of Cars")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "price_distribution.png"
)

plt.show()


# ==========================================
# 10. PRICE BOX PLOT
# ==========================================

plt.figure(figsize=(10, 5))

sns.boxplot(x=df["price"])

plt.xscale("log")

plt.title("Car Price Outlier Detection")

plt.xlabel("Car Price (Log Scale)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "price_outliers.png"
)

plt.show()


# ==========================================
# 11. PRICE GROUPS
# ==========================================

bins = [
    0,
    10000,
    20000,
    30000,
    50000,
    100000,
    float("inf")
]

labels = [
    "Below 10K",
    "10K-20K",
    "20K-30K",
    "30K-50K",
    "50K-100K",
    "Above 100K"
]

price_groups = pd.cut(
    df["price"],
    bins=bins,
    labels=labels
)

print("\n========== PRICE GROUP COUNTS ==========")

print(price_groups.value_counts(sort=False))


print("\n========== AUDIT COMPLETED ==========")