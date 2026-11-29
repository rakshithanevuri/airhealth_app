import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Air Quality Health Risk Prediction", layout="wide")

# Load models and data
ensemble_model = joblib.load(os.path.join(os.path.dirname(__file__), "ensemble_model.pkl"))
scaler = joblib.load(os.path.join(os.path.dirname(__file__), "scaler.pkl"))

features = ['PM10', 'PM2_5', 'NO2', 'SO2', 'O3', 'Temperature', 'Humidity', 'WindSpeed']
# Configure OPENWEATHER_API_KEY in Streamlit Cloud Secrets.
try:
    API_KEY = st.secrets.get("OPENWEATHER_API_KEY", "")
except Exception:
    API_KEY = os.getenv("OPENWEATHER_API_KEY", "")

def fetch_city_air_weather(city_name, api_key=None):
    api_key = api_key or API_KEY
    if not api_key:
        st.error("OpenWeatherMap API key is not configured. Add OPENWEATHER_API_KEY to Streamlit Secrets.")
        return None
    geo_url = f"https://api.openweathermap.org/geo/1.0/direct?q={city_name}&limit=1&appid={api_key}"
    geo_resp = requests.get(geo_url, timeout=15).json()
    if not geo_resp:
        return None
    lat, lon = geo_resp[0]['lat'], geo_resp[0]['lon']

    air_url = f"https://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={api_key}"
    air_resp = requests.get(air_url, timeout=15).json()
    if 'list' not in air_resp or len(air_resp['list']) == 0:
        return None
    components = air_resp['list'][0]['components']

    weather_url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={api_key}"
    weather_resp = requests.get(weather_url, timeout=15).json()
    if 'main' not in weather_resp:
        return None
    main_weather = weather_resp['main']
    wind_speed = weather_resp.get('wind', {}).get('speed', 0.0)

    data = {
        'PM10': components.get('pm10', 0),
        'PM2_5': components.get('pm2_5', 0),
        'NO2': components.get('no2', 0),
        'SO2': components.get('so2', 0),
        'O3': components.get('o3', 0),
        'Temperature': main_weather.get('temp', 273.15) - 273.15,
        'Humidity': main_weather.get('humidity', 0),
        'WindSpeed': wind_speed
    }
    return pd.DataFrame([data], columns=features)

def get_aqi_category_and_risk(aqi):
    if aqi <= 50:
        return "Good", "Low risk of health issues", "Air quality is satisfactory. No precautions needed."
    elif aqi <= 100:
        return "Moderate", "Acceptable air quality", "Unusually sensitive individuals should limit outdoor exertion."
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups", "Increased risk for respiratory issues", "Sensitive groups should reduce prolonged exertion."
    elif aqi <= 200:
        return "Unhealthy", "Everyone may experience health effects", "Limit outdoor activities."
    elif aqi <= 300:
        return "Very Unhealthy", "Health warnings of emergency conditions", "Avoid outdoor activities."
    else:
        return "Hazardous", "Serious health effects for everyone", "Remain indoors and avoid exertion."

def calculate_aqi(row):
    return (row['PM2_5'] * 2 + row['PM10']) / 3

# Sidebar input mode
mode = st.sidebar.radio("Select Input Mode:", ["Real-Time City Data", "Manual Input"])

# City comparison (only real-time)
if mode == "Real-Time City Data":
    st.sidebar.markdown("---")
    st.sidebar.write("### City-wise AQI Comparison (Real-Time)")
    city_inputs = []
    for i in range(4):
        city_inputs.append(st.sidebar.text_input(f"City {i+1}", ""))

# Main Title
st.title("🌍 Air Quality Based Health Risk Prediction")

# Real-Time Prediction
if mode == "Real-Time City Data":
    use_current = st.checkbox("📍 Use My Current Location")
    if use_current:
        city = "Hyderabad"
        st.success(f"detected city : {city}")
    else:
        city = st.text_input("Enter City Name")

    if st.button("Predict Health Risk for City"):
        if city.strip() == "":
            st.warning("Please enter a city name.")
        else:
            df = fetch_city_air_weather(city)
            if df is not None:
                scaled_df = scaler.transform(df)
                scaled_df = pd.DataFrame(scaled_df, columns=features)
                pred = ensemble_model.predict(scaled_df)[0]

                aqi_val = calculate_aqi(df.iloc[0])
                category, risk, recommendation = get_aqi_category_and_risk(aqi_val)
                dominant_pollutant = df[['PM10', 'PM2_5', 'NO2', 'SO2', 'O3']].idxmax(axis=1).values[0]

                st.success(f"City: {city}")
                st.info(f"Predicted Health Class: {pred}")
                st.warning(f"AQI: {aqi_val:.2f} - Category: {category}")
                st.text(f"Health Risk: {risk}")
                st.text(f"Recommendation: {recommendation}")
                st.text(f"Dominant Pollutant: {dominant_pollutant}")
            else:
                st.error("City data could not be retrieved.")

    # --- City-wise Comparison Section ---
    st.header("City-wise Realtime AQI Comparison")
    if st.button("Compare Cities"):
        compare_results = []
        for city_name in city_inputs:
            if city_name.strip():
                df = fetch_city_air_weather(city_name)
                if df is not None:
                    aqi_val = calculate_aqi(df.iloc[0])
                    scaled = scaler.transform(df)
                    pred_class = ensemble_model.predict(scaled)[0]
                    compare_results.append((city_name, aqi_val, pred_class))
                else:
                    compare_results.append((city_name, None, None))

        comp_df = pd.DataFrame(compare_results, columns=["City", "AQI", "Predicted Class"]).dropna()
        if not comp_df.empty:
            st.dataframe(comp_df)
            fig, ax = plt.subplots(figsize=(3, 3))
            ax.pie(comp_df['AQI'], labels=comp_df['City'], autopct='%1.1f%%', startangle=90)
            ax.axis('equal')
            st.pyplot(fig)
        else:
            st.warning("No valid city data to compare.")

# Manual Input
elif mode == "Manual Input":
    st.subheader("Enter Pollutant and Weather Data Using Sliders")

    input_data = {}
    input_data['PM10'] = st.slider("PM10 (µg/m³)", 0.0, 500.0, 100.0)
    input_data['PM2_5'] = st.slider("PM2.5 (µg/m³)", 0.0, 500.0, 50.0)
    input_data['NO2'] = st.slider("NO2 (µg/m³)", 0.0, 200.0, 40.0)
    input_data['SO2'] = st.slider("SO2 (µg/m³)", 0.0, 200.0, 10.0)
    input_data['O3'] = st.slider("O3 (µg/m³)", 0.0, 300.0, 20.0)
    input_data['Temperature'] = st.slider("Temperature (°C)", -30.0, 60.0, 30.0)
    input_data['Humidity'] = st.slider("Humidity (%)", 0.0, 100.0, 60.0)
    input_data['WindSpeed'] = st.slider("Wind Speed (m/s)", 0.0, 20.0, 2.0)

    if st.button("Predict Health Risk"):
        df_manual = pd.DataFrame([input_data], columns=features)
        scaled_manual = scaler.transform(df_manual)
        scaled_manual = pd.DataFrame(scaled_manual, columns=features)

        pred_manual = ensemble_model.predict(scaled_manual)[0]
        aqi_manual = calculate_aqi(df_manual.iloc[0])
        category, risk, recommendation = get_aqi_category_and_risk(aqi_manual)
        dominant_pollutant = df_manual[['PM10', 'PM2_5', 'NO2', 'SO2', 'O3']].idxmax(axis=1).values[0]

        st.success("Prediction Results:")
        st.info(f"Predicted Health Class: {pred_manual}")
        st.warning(f"AQI: {aqi_manual:.2f} - Category: {category}")
        st.text(f"Health Risk: {risk}")
        st.text(f"Recommendation: {recommendation}")
        st.text(f"Dominant Pollutant: {dominant_pollutant}")
