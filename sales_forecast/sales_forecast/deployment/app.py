
import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

# Model details from our project
HF_REPO_ID = "shikarinram/sales_forecast-model"
HF_MODEL_FILENAME = "best_model.pkl"

model_path = hf_hub_download(
    repo_id=HF_REPO_ID,
    filename=HF_MODEL_FILENAME
)

model = joblib.load(model_path)

st.title("Sales Forecast Prediction")
st.write("Enter the product and store details to predict sales.")

# Input fields based on X_train features before one-hot encoding
product_weight = st.number_input("Product Weight", min_value=1.0, max_value=30.0, value=12.0, step=0.1)
product_sugar_content = st.selectbox("Product Sugar Content", ['Low Sugar', 'Regular', 'No Sugar'])
product_allocated_area = st.number_input("Product Allocated Area", min_value=0.001, max_value=0.5, value=0.1, step=0.001, format="%.3f")
product_type = st.selectbox("Product Type", ['Frozen Foods', 'Dairy', 'Canned', 'Baking Goods', 'Health and Hygiene', 'Snack Foods', 'Meat', 'Household', 'Hard Drinks', 'Fruits and Vegetables', 'Breads', 'Soft Drinks', 'Breakfast', 'Others', 'Starchy Foods', 'Seafood'])
product_mrp = st.number_input("Product MRP", min_value=10.0, max_value=300.0, value=150.0, step=0.1)
store_id = st.selectbox("Store ID", ['OUT004', 'OUT003', 'OUT001', 'OUT002'])
store_establishment_year = st.number_input("Store Establishment Year", min_value=1980, max_value=2024, value=2000, step=1)
store_size = st.selectbox("Store Size", ['Medium', 'High', 'Small'])
store_location_city_type = st.selectbox("Store Location City Type", ['Tier 2', 'Tier 1', 'Tier 3'])
store_type = st.selectbox("Store Type", ['Supermarket Type2', 'Departmental Store', 'Supermarket Type1', 'Food Mart'])
product_id_prefix = st.selectbox("Product ID Prefix (e.g., FD, NC, DR)", ['FD', 'NC', 'DR'])

if st.button("Predict Sales"):
    # Create a DataFrame with input values
    input_df = pd.DataFrame({
        'Product_Weight': [product_weight],
        'Product_Sugar_Content': [product_sugar_content],
        'Product_Allocated_Area': [product_allocated_area],
        'Product_Type': [product_type],
        'Product_MRP': [product_mrp],
        'Store_Id': [store_id],
        'Store_Establishment_Year': [store_establishment_year],
        'Store_Size': [store_size],
        'Store_Location_City_Type': [store_location_city_type],
        'Store_Type': [store_type],
        'Product_Category': [product_id_prefix]
    })

    # Recalculate derived features as done in preprocessing
    current_year = 2025 # This should match the value used during training
    input_df['Store_Age'] = current_year - input_df['Store_Establishment_Year']
    input_df['Store_Type_Location'] = input_df['Store_Type'] + '_' + input_df['Store_Location_City_Type']
    input_df['Price_per_Unit_Weight'] = input_df['Product_MRP'] / input_df['Product_Weight']
    
    # Ensure column order matches X_train if not already handled by the pipeline
    # This is crucial for consistency if the pipeline doesn't explicitly handle column order.
    # The ColumnTransformer 'passthrough' will pass through columns not specified.
    # The order of columns in the input_df *must* match the order of columns in X_train for the model to work correctly.
    # Let's explicitly define the final columns and their order as per our X_train
    final_columns = [
        'Product_Weight', 'Product_Sugar_Content', 'Product_Allocated_Area',
        'Product_Type', 'Product_MRP', 'Store_Id', 'Store_Establishment_Year',
        'Store_Size', 'Store_Location_City_Type', 'Store_Type',
        'Product_Category', 'Store_Type_Location', 'Store_Age', 'Price_per_Unit_Weight'
    ]
    input_df = input_df[final_columns]

    # Make prediction
    prediction = model.predict(input_df)

    st.success(f"Predicted Product Store Sales Total: ${prediction[0]:.2f}")
