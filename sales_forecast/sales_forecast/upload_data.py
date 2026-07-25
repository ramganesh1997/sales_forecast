
import os
from huggingface_hub import HfApi

# Create sales_forecast/data directory if it doesn't exist (for download cache/local copy)
os.makedirs("sales_forecast/data", exist_ok=True)

api = HfApi()

# Create Hugging Face Dataset repo if it doesn't exist
api.create_repo(
    repo_id="shikarinram/sales_forecast-dataset",
    repo_type="dataset",
    exist_ok=True
)

# Upload SuperKart.csv (raw data) - assuming it's copied to sales_forecast/data for consistency
api.upload_file(
    path_or_fileobj="sales_forecast/data/SuperKart.csv", # Assumes SuperKart.csv is in sales_forecast/data
    path_in_repo="SuperKart.csv",
    repo_id="shikarinram/sales_forecast-dataset",
    repo_type="dataset"
)

print("SuperKart.csv uploaded successfully to Hugging Face Hub.")
