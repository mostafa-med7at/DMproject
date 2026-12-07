# ==========================================
# CAR PRICE PREDICTION
# MODELS TRAINING AND EVALUATION
# ==========================================

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from scipy.sparse import load_npz

from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

print("\n========== LOADING DATA ==========")

X_train = load_npz(
    OUTPUT_DIR / "X_train_processed.npz"
)

X_test = load_npz(
    OUTPUT_DIR / "X_test_processed.npz"
)

y_train = np.load(
    OUTPUT_DIR / "y_train.npy"
)

y_test = np.load(
    OUTPUT_DIR / "y_test.npy"
)

print("Training Features:", X_train.shape)

print("Testing Features:", X_test.shape)

print("Training Targets:", y_train.shape)

print("Testing Targets:", y_test.shape)


# ==========================================
# 3. TRANSFORM TARGET
# ==========================================

# Car prices have a highly skewed distribution.
# Log transformation helps reduce this skewness.

y_train_log = np.log1p(y_train)


# ==========================================
# 4. DEFINE REGRESSION MODELS
# ==========================================

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

}


# ==========================================
# 5. TRAIN MODELS AND MAKE PREDICTIONS
# ==========================================

results = []

predictions = {}

trained_models = {}

print("\n========== MODEL TRAINING ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model using logarithmic prices

    model.fit(
        X_train,
        y_train_log
    )

    # Predict logarithmic prices

    predictions_log = model.predict(X_test)

    # Convert predictions back to actual prices

    predictions_price = np.expm1(
        predictions_log
    )

    # Prices cannot be negative

    predictions_price = np.maximum(
        predictions_price,
        0
    )

    predictions[name] = predictions_price

    trained_models[name] = model

    # ======================================
    # 6. EVALUATION METRICS
    # ======================================

    mse = mean_squared_error(
        y_test,
        predictions_price
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_test,
        predictions_price
    )

    r2 = r2_score(
        y_test,
        predictions_price
    )

    results.append({

        "Model": name,

        "MSE": mse,

        "RMSE": rmse,

        "MAE": mae,

        "R2 Score": r2

    })

    print(f"{name} completed!")

    print("MSE:", mse)

    print("RMSE:", rmse)

    print("MAE:", mae)

    print("R2 Score:", r2)


# ==========================================
# 7. COMPARE MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE"
)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))


# Save evaluation results

results_df.to_csv(

    OUTPUT_DIR / "model_comparison.csv",

    index=False

)


# ==========================================
# 8. IDENTIFY BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_predictions = predictions[best_model_name]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model_name)

print("Best RMSE:", results_df.iloc[0]["RMSE"])

print("Best R2:", results_df.iloc[0]["R2 Score"])


# ==========================================
# 9. SAVE TRAINED MODELS
# ==========================================

for name, model in trained_models.items():

    filename = name.lower().replace(
        " ",
        "_"
    )

    joblib.dump(

        model,

        OUTPUT_DIR / f"{filename}.pkl"

    )


# Save best model name

joblib.dump(

    best_model_name,

    OUTPUT_DIR / "best_model_name.pkl"

)


# ==========================================
# 10. ACTUAL VS PREDICTED VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 6))

plt.scatter(

    y_test,

    best_predictions,

    alpha=0.5

)

minimum = min(
    y_test.min(),
    best_predictions.min()
)

maximum = max(
    y_test.max(),
    best_predictions.max()
)

plt.plot(

    [minimum, maximum],

    [minimum, maximum],

    linestyle="--"

)

plt.xlabel("Actual Car Prices")

plt.ylabel("Predicted Car Prices")

plt.title(
    f"Actual vs Predicted Prices - {best_model_name}"
)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "actual_vs_predicted.png"

)

plt.show()


# ==========================================
# 11. RESIDUAL VISUALIZATION
# ==========================================

residuals = y_test - best_predictions

plt.figure(figsize=(10, 6))

plt.scatter(

    best_predictions,

    residuals,

    alpha=0.5

)

plt.axhline(

    y=0,

    linestyle="--"

)

plt.xlabel("Predicted Prices")

plt.ylabel("Residuals")

plt.title("Residual Plot")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "residual_plot.png"

)

plt.show()


# ==========================================
# 12. MODEL COMPARISON VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(

    results_df["Model"],

    results_df["RMSE"]

)

plt.xlabel("Regression Models")

plt.ylabel("RMSE")

plt.title("Comparison of Regression Models")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "model_comparison.png"

)

plt.show()


# ==========================================
# 13. SAVE ACTUAL AND PREDICTED RESULTS
# ==========================================

comparison = pd.DataFrame({

    "Actual Price": y_test,

    "Predicted Price": best_predictions,

    "Residual": residuals

})

comparison.to_csv(

    OUTPUT_DIR / "predicted_vs_actual.csv",

    index=False

)


# ==========================================
# 14. PREDICT NEW CAR VALUES
# ==========================================

print("\n========== NEW CAR PREDICTION ==========")

# Example car information

new_car = pd.DataFrame({

    "brand": ["Toyota"],

    "model": ["Camry"],

    "model_year": [2022],

    "milage": [30000],

    "fuel_type": ["Gasoline"],

    "engine": ["2.5L 4-Cylinder"],

    "transmission": ["Automatic"],

    "ext_col": ["Black"],

    "int_col": ["Black"],

    "accident": ["None reported"],

    "clean_title": ["Yes"]

})


# Load preprocessing objects

preprocessor = joblib.load(

    OUTPUT_DIR / "preprocessor.pkl"

)

selector = joblib.load(

    OUTPUT_DIR / "feature_selector.pkl"

)


# Transform new car using existing preprocessing

new_car_encoded = preprocessor.transform(

    new_car

)

new_car_selected = selector.transform(

    new_car_encoded

)


# Predict using best model

new_prediction_log = best_model.predict(

    new_car_selected

)

new_prediction = np.expm1(

    new_prediction_log

)[0]

new_prediction = max(0, new_prediction)


print("New Car Information:")

print(new_car.to_string(index=False))

print("\nPredicted Car Price:", round(new_prediction, 2))


# ==========================================
# 15. FINISHED
# ==========================================

print("\n========== MODELS AND EVALUATION COMPLETED ==========")
