import streamlit as st
import joblib
import pandas as pd
import os

st.write("Current project folder:", os.getcwd())

# Load saved models
revenue_model = joblib.load("revenue_model.pkl")
profit_loss_model = joblib.load("profit_loss_model.pkl")

# Load saved feature lists
revenue_features = joblib.load("revenue_features.pkl")
profit_loss_features = joblib.load("profit_loss_features.pkl")

# Load scaler
input_scaler = joblib.load("input_scaler.pkl")
revenue_scaler = joblib.load("revenue_scaler.pkl")

# Streamlit page
st.title("Marketing Campaign Performance Predictor")

st.success("Models loaded successfully!")

st.write("Revenue model features:", len(revenue_features))
st.write("Profit/Loss model features:", len(profit_loss_features))

st.subheader("Enter Campaign Details")

# Numerical inputs
clicks = st.number_input(
    "Clicks",
    min_value=0.0,
    value=1000.0
)

acquisition_cost = st.number_input(
    "Acquisition Cost",
    min_value=0.0,
    value=100.0
)

# Categorical inputs
campaign_type = st.selectbox(
    "Campaign Type",
    [
        "Influencer",
        "Paid Ads",
        "SEO",
        "Social Media"
    ]
)

target_audience = st.selectbox(
    "Target Audience",
    [
        "Premium Shoppers",
        "Tier 2 City Customers",
        "Working Women",
        "Youth",
        "college Students"
    ]
)

language = st.selectbox(
    "Language",
    [
        "Bengali",
        "English",
        "Hindi",
        "Tamil"
    ]
)

customer_segment = st.selectbox(
    "Customer Segment",
    [
        "College Students",
        "Premium Shoppers",
        "Tier 2 City Customers",
        "Working Women",
        "Youth"
    ]
)
# Get Channel Used options from trained model features
channel_options = [
    col.replace("Channel_Used_", "")
    for col in revenue_features
    if col.startswith("Channel_Used_")
]

# Add the reference category dropped during one-hot encoding
channel_options.append("Email")
st.write("Channel options:", len(channel_options))

# Channel Used dropdown
channel_used = st.selectbox(
    "Channel Used",
    sorted(channel_options)
)

# Show entered input
if st.button("Show Input"):
    input_preview = pd.DataFrame({
        "Clicks": [clicks],
        "Acquisition_Cost": [acquisition_cost],
        "Campaign_Type": [campaign_type],
        "Target_Audience": [target_audience],
        "Channel_Used": [channel_used],
        "Language": [language],
        "Customer_Segment": [customer_segment]
    })

    st.subheader("Entered Campaign Details")
    st.dataframe(input_preview)

# Create raw input dataframe
input_data = pd.DataFrame({
    "Clicks": [clicks],
    "Acquisition_Cost": [acquisition_cost],
    "Campaign_Type": [campaign_type],
    "Target_Audience": [target_audience],
    "Channel_Used": [channel_used],
    "Language": [language],
    "Customer_Segment": [customer_segment]
})

# Scale numerical values
input_data[['Clicks', 'Acquisition_Cost']] = input_scaler.transform(
    input_data[['Clicks', 'Acquisition_Cost']]
)

# Create dataframe with all model features set to 0
input_encoded = pd.DataFrame(
    0,
    index=[0],
    columns=revenue_features,
    dtype=float
)

# Add scaled numerical values
input_encoded.loc[0, 'Clicks'] = input_data.loc[0, 'Clicks']
input_encoded.loc[0, 'Acquisition_Cost'] = input_data.loc[0, 'Acquisition_Cost']

# Set selected categorical values to 1
categorical_values = {
    'Campaign_Type': campaign_type,
    'Target_Audience': target_audience,
    'Channel_Used': channel_used,
    'Language': language,
    'Customer_Segment': customer_segment
}

for column, value in categorical_values.items():
    encoded_column = f"{column}_{value}"

    if encoded_column in input_encoded.columns:
        input_encoded.loc[0, encoded_column] = 1

st.write("Encoded input shape:", input_encoded.shape)

# Prediction section


if st.button("Predict"):

    # Revenue Prediction - scaled value
    revenue_prediction_scaled = revenue_model.predict(input_encoded)[0]

    # Convert scaled Revenue back to original value
    revenue_prediction = revenue_scaler.inverse_transform(
        [[revenue_prediction_scaled]]
    )[0][0]

    # Profit/Loss Prediction
    profit_loss_prediction = profit_loss_model.predict(input_encoded)[0]

    st.subheader("Prediction Results")

    st.success(f"Predicted Revenue: ₹{revenue_prediction:,.2f}")

    if profit_loss_prediction == 1:
        st.success("Campaign Prediction: Profit")
    else:
        st.error("Campaign Prediction: Loss")