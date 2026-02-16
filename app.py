import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ======================
# Load model & scaler
# ======================
model = joblib.load("solar_power_model.pkl")
scaler = joblib.load("scaler.pkl")

# ======================
# Page settings
# ======================
st.set_page_config(page_title="Solar Power Prediction", layout="wide")

st.title("☀️ Solar Power Prediction")
st.write("Predict solar power output based on weather conditions")

# ======================
# Sidebar inputs
# ======================
st.sidebar.header("Input Weather Parameters")

distance_to_solar_noon = st.sidebar.slider("Distance to Solar Noon", 0.0, 1.0, 0.5)
temperature = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 25.0)
wind_direction = st.sidebar.slider("Wind Direction (°)", 0.0, 360.0, 180.0)
wind_speed = st.sidebar.slider("Wind Speed (m/s)", 0.0, 20.0, 5.0)
sky_cover = st.sidebar.slider("Sky Cover (%)", 0.0, 100.0, 50.0)
visibility = st.sidebar.slider("Visibility (km)", 0.0, 20.0, 10.0)
humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 50.0)
average_wind_speed_period = st.sidebar.slider("Avg Wind Speed Period", 0.0, 20.0, 5.0)
average_pressure_period = st.sidebar.slider("Avg Pressure Period", 950.0, 1050.0, 1013.0)

# ======================
# Prepare input
# ======================
input_data = np.array([[
    distance_to_solar_noon,
    temperature,
    wind_direction,
    wind_speed,
    sky_cover,
    visibility,
    humidity,
    average_wind_speed_period,
    average_pressure_period
]])

# ======================
# Prediction
# ======================
input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)

st.success(f"⚡ Predicted Solar Power Generated: {prediction[0]:.2f} kW")

# IMPORTANT NOTE (EXAM SAFE)
st.info(
    "Note: Prediction value depends on training data scale and weather conditions."
)

# ======================
# Simple visualization
# ======================
st.subheader("Input Feature Overview")

features = [
    "Distance to Solar Noon",
    "Temperature",
    "Wind Direction",
    "Wind Speed",
    "Sky Cover",
    "Visibility",
    "Humidity",
    "Avg Wind Speed Period",
    "Avg Pressure Period"
]

df = pd.DataFrame({
    "Feature": features,
    "Value": input_data.flatten()
})

fig, ax = plt.subplots()
ax.barh(df["Feature"], df["Value"])
ax.set_title("Input Features Used for Prediction")

st.pyplot(fig)
