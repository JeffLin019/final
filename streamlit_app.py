
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("random_forest_model.joblib")

st.title("飯店訂單取消預測模型")

hotel = st.selectbox("Hotel", ["Resort Hotel", "City Hotel"])
lead_time = st.slider("Lead Time", 0, 700, 100)
adr = st.slider("ADR", 0.0, 500.0, 100.0)
special = st.slider("Special Requests", 0, 5, 1)

input_df = pd.DataFrame([{
    "hotel": hotel,
    "lead_time": lead_time,
    "arrival_date_year": 2017,
    "arrival_date_month": "August",
    "arrival_date_week_number": 35,
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "assigned_room_type": "A",
    "booking_changes": 0,
    "deposit_type": "No Deposit",
    "agent": 0,
    "company": 0,
    "days_in_waiting_list": 0,
    "customer_type": "Transient",
    "adr": adr,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": special,
    "total_guests": 2,
    "total_nights": 3,
    "room_changed": 0
}])

if st.button("Predict"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.error(f"預測結果：取消 ({prob:.2%})")
    else:
        st.success(f"預測結果：未取消 ({1-prob:.2%})")
