
import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os
from huggingface_hub import hf_hub_download, HfApi

# Create sales_forecast/model_building directory if it doesn't exist
os.makedirs("sales_forecast/model_building", exist_ok=True)

# Download train.csv and test.csv from Hugging Face Hub
hf_dataset_repo_id = "shikarinram/sales_forecast-dataset"
train_data_path = hf_hub_download(
    repo_id=hf_dataset_repo_id,
    filename="train.csv",
    cache_dir="sales_forecast/data"
)
test_data_path = hf_hub_download(
    repo_id=hf_dataset_repo_id,
    filename="test.csv",
    cache_dir="sales_forecast/data"
)

train_df = pd.read_csv(train_data_path)
test_df = pd.read_csv(test_data_path)

# Split features and target
X_train = train_df.drop("Product_Store_Sales_Total", axis=1)
y_train = train_df["Product_Store_Sales_Total"]

X_test = test_df.drop("Product_Store_Sales_Total", axis=1)
y_test = test_df["Product_Store_Sales_Total"]

# Categorical columns
cat_cols = X_train.select_dtypes(include="object").columns

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ],
    remainder="passthrough"
)

# Pipeline with XGBRegressor
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(random_state=42))
])

# Hyperparameter tuning
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 5],
    "model__learning_rate": [0.05, 0.1]
}

mlflow.set_experiment("sales_forecast_Prediction")

with mlflow.start_run():
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring="neg_mean_squared_error",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Predictions
    y_pred = best_model.predict(X_test)

    # Calculate regression metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Log parameters
    mlflow.log_params(grid_search.best_params_)

    # Log regression metrics
    mlflow.log_metric("mse", mse)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2_score", r2)

    # Log model with cloudpickle serialization
    mlflow.sklearn.log_model(best_model, "model", serialization_format='cloudpickle')

    # Save model locally
    joblib.dump(best_model, "sales_forecast/model_building/best_model.pkl")

    print("Best Parameters:", grid_search.best_params_)
    print("Mean Squared Error (MSE):", mse)
    print("Root Mean Squared Error (RMSE):", rmse)
    print("R-squared (R2):", r2)
    print("Model saved successfully.")

    # Upload model to Hugging Face Hub
    api = HfApi()
    api.create_repo(
        repo_id="shikarinram/sales_forecast-model",
        repo_type="model",
        exist_ok=True
    )
    api.upload_file(
        path_or_fileobj="sales_forecast/model_building/best_model.pkl",
        path_in_repo="best_model.pkl",
        repo_id="shikarinram/sales_forecast-model",
        repo_type="model"
    )
    print("Model uploaded successfully to Hugging Face Hub.")
