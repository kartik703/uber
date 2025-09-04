import streamlit as st
import joblib
import pandas as pd

# Load model and feature list
model = joblib.load("booking_success_model.pkl")
features = joblib.load("model_features.pkl")

st.title("🚗 Booking Success Predictor")

# User input
ride_distance = st.slider("Ride Distance (km)", 0.5, 100.0, 10.0)
booking_value = st.slider("Booking Value (INR)", 50, 1000, 300)
driver_rating = st.slider("Driver Rating", 1.0, 5.0, 4.5)
customer_rating = st.slider("Customer Rating", 1.0, 5.0, 4.5)
hour = st.slider("Hour of Day", 0, 23, 14)
weekday = st.selectbox("Weekday", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
vehicle = st.selectbox("Vehicle Type", ["Go Sedan", "Bike", "Auto", "eBike", "Premier Sedan", "Uber XL", "Go Mini"])
pickup = st.selectbox("Pickup Location", ["Khandsa", "Madipur", "Mehrauli", "Saket", "Other"])
drop = st.selectbox("Drop Location", ["Khan Market", "Dwarka", "Inderlok", "Other"])
payment = st.selectbox("Payment Method", ["UPI", "Debit Card", "Cash", "Other"])

# Init input vector
input_data = pd.DataFrame(columns=features)
input_data.loc[0] = 0

# Fill values
input_data.at[0, "Ride Distance"] = ride_distance
input_data.at[0, "Booking Value"] = booking_value
input_data.at[0, "Driver Ratings"] = float(driver_rating)
input_data.at[0, "Customer Rating"] = float(customer_rating)
input_data.at[0, "Hour"] = hour
input_data.at[0, "Weekday"] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(weekday)

def set_feature(prefix, value):
    col = f"{prefix}_{value}"
    if col in input_data.columns:
        input_data.at[0, col] = 1

set_feature("Vehicle Type", vehicle)
set_feature("Pickup Location", pickup)
set_feature("Drop Location", drop)
set_feature("Payment Method", payment)

if st.button("🔍 Predict"):
    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]
    st.success(f"✅ Prediction: {'Completed' if pred == 1 else 'Failed'} (Confidence: {prob:.2%})")
