
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="AQI Bucket Predictor")

model = joblib.load("aqi_model.pkl")

st.title("AQI Bucket Classification")

city = st.text_input("City", "Ahmedabad")
pm25 = st.number_input("PM2.5", value=50.0)
no = st.number_input("NO", value=20.0)
no2 = st.number_input("NO2", value=30.0)
nox = st.number_input("NOx", value=40.0)
co = st.number_input("CO", value=1.0)
so2 = st.number_input("SO2", value=10.0)
o3 = st.number_input("O3", value=20.0)
benzene = st.number_input("Benzene", value=2.0)
aqi = st.number_input("AQI", value=100.0)

if st.button("Predict AQI Bucket"):
    df = pd.DataFrame({
        "City":[city],
        "PM2.5":[pm25],
        "NO":[no],
        "NO2":[no2],
        "NOx":[nox],
        "CO":[co],
        "SO2":[so2],
        "O3":[o3],
        "Benzene":[benzene],
        "AQI":[aqi]
    })
    pred = model.predict(df)[0]
    st.success(f"Predicted AQI Bucket: {pred}")
