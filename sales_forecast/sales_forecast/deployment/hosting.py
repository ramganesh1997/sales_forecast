
from huggingface_hub import HfApi

api = HfApi()

api.upload_file(
    path_or_fileobj="sales_forecast/deployment/app.py",
    path_in_repo="app.py",
    repo_id="shikarinram/sales_forecast-space",
    repo_type="space"
)

api.upload_file(
    path_or_fileobj="sales_forecast/deployment/requirements.txt",
    path_in_repo="requirements.txt",
    repo_id="shikarinram/sales_forecast-space",
    repo_type="space"
)
api.upload_file(
    path_or_fileobj="sales_forecast/deployment/Dockerfile",
    path_in_repo="Dockerfile",
    repo_id="shikarinram/sales_forecast-space",
    repo_type="space"
)

print("Deployment files uploaded successfully.")
