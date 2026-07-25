
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
from huggingface_hub import hf_hub_download

# Create sales_forecast/data directory if it doesn't exist
os.makedirs("sales_forecast/data", exist_ok=True)

# Download SuperKart.csv from Hugging Face Hub
hf_dataset_repo_id = "shikarinram/sales_forecast-dataset"
hf_dataset_filename = "SuperKart.csv"

raw_data_path = hf_hub_download(
    repo_id=hf_dataset_repo_id,
    filename=hf_dataset_filename,
    cache_dir="sales_forecast/data" # Cache it in our data directory
)

df = pd.read_csv(raw_data_path)

# Data Cleaning and Feature Engineering (from previous cells)
# Replacing 'reg' with 'Regular'
df.Product_Sugar_Content.replace(to_replace=["reg"], value=["Regular"], inplace=True)

# Create a new feature from the first 2 characters in each Product_Id
df['Product_Category'] = df['Product_Id'].str[:2]
# Drop the 'Product_Id' column
df.drop('Product_Id', axis=1, inplace=True)

# Interaction between Store_Type and Store_Location_City_Type
df['Store_Type_Location'] = df['Store_Type'] + '_' + df['Store_Location_City_Type']

# Calculate age of each store using 2025 as the reference year
current_year = 2025
df['Store_Age'] = current_year - df['Store_Establishment_Year']

# Calculate Price_per_Unit_Weight
df['Price_per_Unit_Weight'] = df['Product_MRP'] / df['Product_Weight']

# Train-Test Split
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

# Save train and test data
train_df.to_csv("sales_forecast/data/train.csv", index=False)
test_df.to_csv("sales_forecast/data/test.csv", index=False)

print("Data preparation complete. train.csv and test.csv saved.")
