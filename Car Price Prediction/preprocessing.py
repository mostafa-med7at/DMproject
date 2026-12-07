# ==========================================
# CAR PRICE PREDICTION
# DATA PREPROCESSING
# ENCODING + SCALING + FEATURE SELECTION
# ==========================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from scipy.sparse import csr_matrix, save_npz

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.impute import SimpleImputer

from sklearn.feature_selection import SelectPercentile, f_regression


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "used_cars_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

print("Rows:", df.shape[0])

print("Columns:", df.shape[1])


# ==========================================
# 3. REMOVE DUPLICATES
# ==========================================

df = df.drop_duplicates()

print("\nDuplicates Removed Successfully!")


# ==========================================
# 4. DEFINE FEATURES AND TARGET
# ==========================================

categorical_features = [

    "brand",
    "model",
    "fuel_type",
    "engine",
    "transmission",
    "ext_col",
    "int_col",
    "accident",
    "clean_title"

]

numerical_features = [

    "model_year",
    "milage"

]

target = "price"

features = categorical_features + numerical_features


# ==========================================
# 5. HANDLE UNKNOWN VALUES
# ==========================================

missing_tokens = [

    "",
    "-",
    "–",
    "—",
    "unknown",
    "not supported",
    "n/a",
    "na"

]

for column in categorical_features:

    df[column] = df[column].map(

        lambda value:

        np.nan

        if isinstance(value, str)

        and value.strip().lower() in missing_tokens

        else value.strip()

        if isinstance(value, str)

        else value

    )


print("\n========== UNKNOWN VALUES ==========")

print(df[categorical_features].isnull().sum())


# ==========================================
# 6. CONVERT NUMERICAL COLUMNS
# ==========================================

for column in numerical_features + [target]:

    df[column] = pd.to_numeric(

        df[column],

        errors="coerce"

    )


# ==========================================
# 7. REMOVE INVALID TARGET VALUES
# ==========================================

df = df.dropna(subset=[target])

df = df[df[target] > 0]


# ==========================================
# 8. DEFINE X AND Y
# ==========================================

X = df[features].copy()

y = df[target].copy()


print("\n========== FEATURES AND TARGET ==========")

print("X Shape:", X.shape)

print("Y Shape:", y.shape)




# ==========================================
# 9. OUTLIERS DETECTION
# ==========================================

print("\n========== OUTLIERS DETECTION ==========")

for column in numerical_features + [target]:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = (
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    )

    print(column, "Outliers:", outliers.sum())


# ==========================================
# 9.1 EXPENSIVE CARS ANALYSIS
# ==========================================

print("\n========== EXPENSIVE CARS ANALYSIS ==========")

print("\nPrice Percentiles:")

print(df["price"].quantile([0.50, 0.75, 0.90, 0.95, 0.99, 1.00]))

print("\nMost Expensive 15 Cars:")

expensive_cars = df.nlargest(15, "price")

print(
    expensive_cars[
        ["brand", "model", "model_year", "milage", "price"]
    ].to_string(index=False)
)

print("\n========== END EXPENSIVE CARS ANALYSIS ==========")


# ==========================================
# 9.2 EXTREME PRICE INVESTIGATION
# ==========================================

print("\n========== EXTREME PRICE INVESTIGATION ==========")

extreme_cars = df[df["price"] >= 500000]

print("\nNumber of Cars Above $500,000:")
print(len(extreme_cars))

print("\nExtreme Price Records:")

print(
    extreme_cars[
        ["brand", "model", "model_year", "milage",
         "fuel_type", "engine", "price"]
    ].sort_values(
        by="price",
        ascending=False
    ).to_string(index=False)
)

print("\n========== INVESTIGATION COMPLETED ==========")



# ==========================================
# 10. CREATE PRICE GROUPS
# ==========================================

price_bins = [

    0,

    10000,

    20000,

    30000,

    50000,

    100000,

    np.inf

]

price_labels = [

    "Below 10K",

    "10K-20K",

    "20K-30K",

    "30K-50K",

    "50K-100K",

    "Above 100K"

]

price_groups = pd.cut(

    y,

    bins=price_bins,

    labels=price_labels,

    include_lowest=True

)


# ==========================================
# 11. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=price_groups

)


print("\n========== TRAIN / TEST SPLIT ==========")

print("Training:", X_train.shape)

print("Testing:", X_test.shape)


# ==========================================
# 12. NUMERICAL PREPROCESSING
# ==========================================

numerical_pipeline = Pipeline(

    steps=[

        (

            "imputer",

            SimpleImputer(strategy="median")

        ),

        (

            "scaler",

            StandardScaler()

        )

    ]

)


# ==========================================
# 13. CATEGORICAL PREPROCESSING
# ==========================================

categorical_pipeline = Pipeline(

    steps=[

        (

            "imputer",

            SimpleImputer(

                strategy="constant",

                fill_value="Unknown"

            )

        ),

        (

            "encoder",

            OneHotEncoder(

                handle_unknown="ignore",

                min_frequency=10

            )

        )

    ]

)


# ==========================================
# 14. COMBINE PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(

    transformers=[

        (

            "numerical",

            numerical_pipeline,

            numerical_features

        ),

        (

            "categorical",

            categorical_pipeline,

            categorical_features

        )

    ]

)


# ==========================================
# 15. FIT AND TRANSFORM TRAINING DATA
# ==========================================

X_train_encoded = preprocessor.fit_transform(

    X_train

)

X_test_encoded = preprocessor.transform(

    X_test

)


print("\n========== ENCODING AND SCALING ==========")

print(

    "Training Encoded Shape:",

    X_train_encoded.shape

)

print(

    "Testing Encoded Shape:",

    X_test_encoded.shape

)


# ==========================================
# 16. FEATURE SELECTION
# ==========================================

selector = SelectPercentile(

    score_func=f_regression,

    percentile=50

)

# Use logarithmic prices for feature selection

y_train_log = np.log1p(y_train)

X_train_selected = selector.fit_transform(

    X_train_encoded,

    y_train_log

)

X_test_selected = selector.transform(

    X_test_encoded

)


print("\n========== FEATURE SELECTION ==========")

print(

    "Features Before Selection:",

    X_train_encoded.shape[1]

)

print(

    "Features After Selection:",

    X_train_selected.shape[1]

)


# ==========================================
# 17. GET SELECTED FEATURE NAMES
# ==========================================

all_feature_names = preprocessor.get_feature_names_out()

selected_features = all_feature_names[

    selector.get_support()

]

print("\n========== SELECTED FEATURES ==========")

for feature in selected_features:

    print(feature)


# ==========================================
# 18. SAVE PROCESSED DATA
# ==========================================

save_npz(

    OUTPUT_DIR / "X_train_processed.npz",

    csr_matrix(X_train_selected)

)

save_npz(

    OUTPUT_DIR / "X_test_processed.npz",

    csr_matrix(X_test_selected)

)


np.save(

    OUTPUT_DIR / "y_train.npy",

    y_train.values

)

np.save(

    OUTPUT_DIR / "y_test.npy",

    y_test.values

)


# ==========================================
# 19. SAVE PREPROCESSING MODELS
# ==========================================

joblib.dump(

    preprocessor,

    OUTPUT_DIR / "preprocessor.pkl"

)

joblib.dump(

    selector,

    OUTPUT_DIR / "feature_selector.pkl"

)


# ==========================================
# 20. SAVE FEATURE NAMES
# ==========================================

pd.DataFrame(

    {

        "Selected Features": selected_features

    }

).to_csv(

    OUTPUT_DIR / "selected_features.csv",

    index=False

)


# ==========================================
# 21. SAVE TRAIN / TEST RAW DATA
# ==========================================

train_data = X_train.copy()

train_data[target] = y_train

test_data = X_test.copy()

test_data[target] = y_test


train_data.to_csv(

    OUTPUT_DIR / "train_data.csv",

    index=False

)

test_data.to_csv(

    OUTPUT_DIR / "test_data.csv",

    index=False

)


# ==========================================
# 22. FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("Original Features:", len(features))

print("Encoded Features:", X_train_encoded.shape[1])

print("Selected Features:", X_train_selected.shape[1])

print("Training Records:", X_train.shape[0])

print("Testing Records:", X_test.shape[0])


print("\n========== PREPROCESSING COMPLETED ==========")
