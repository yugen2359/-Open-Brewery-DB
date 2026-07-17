import streamlit as st
import pandas as pd
import joblib
import requests
import plotly.graph_objects as go
from datetime import datetime

# --- Page Configuration ---
st.set_page_config(page_title="Live Weather ML Predictor", layout="wide")
st.title("🌍 Real-Time ML Weather Forecaster")
st.markdown("This dashboard fetches **live atmospheric data** via API and passes it through a Machine Learning pipeline to predict temperature.")

# --- Load the Model ---
@st.cache_resource
def load_model():
    try:
        return joblib.load("weather_model.pkl")
    except FileNotFoundError:
        st.error("Model file not found. Please run your training script first.")
        return None

model = load_model()

# --- API Integration Functions ---
def get_coordinates(city_name):
    """Fetches Latitude and Longitude for a given city name."""
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city_name}&count=1&language=en&format=json"
    response = requests.get(geo_url)
    if response.status_code == 200 and "results" in response.json():
        data = response.json()["results"][0]
        return data["latitude"], data["longitude"], data["name"], data["country"]
    return None, None, None, None

def get_live_weather(lat, lon):
    """Fetches real-time weather data for the coordinates."""
    weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m"
    response = requests.get(weather_url)
    if response.status_code == 200:
        return response.json()["current"]
    return None

# --- UI Sidebar: User Input ---
st.sidebar.header("Target Location")
city_input = st.sidebar.text_input("Enter a City", value="Puteaux")

# --- Main Application Logic ---
if city_input and model:
    st.markdown("### 📡 Live API Data Feed")
    
    # 1. Fetch Coordinates
    lat, lon, city, country = get_coordinates(city_input)
    
    if lat and lon:
        st.success(f"Location Found: **{city}, {country}** (Lat: {lat:.2f}, Lon: {lon:.2f})")
        
        # 2. Fetch Live Weather Data
        current_weather = get_live_weather(lat, lon)
        
        if current_weather:
            # Extract metrics
            live_humidity = current_weather["relative_humidity_2m"]
            live_wind = current_weather["wind_speed_10m"]
            live_pressure = current_weather["surface_pressure"]
            actual_temp = current_weather["temperature_2m"]
            
            # Display Live Metrics via API
            col1, col2, col3 = st.columns(3)
            col1.metric("Live Humidity", f"{live_humidity} %")
            col2.metric("Live Wind Speed", f"{live_wind} km/h")
            col3.metric("Live Pressure", f"{live_pressure} hPa")
            
            # 3. Machine Learning Inference
            st.markdown("### 🤖 Machine Learning Inference")
            
            # Format data for the model
            input_df = pd.DataFrame([[live_humidity, live_wind, live_pressure]], 
                                    columns=['humidity', 'wind_speed', 'pressure'])
            
            # Predict
            ml_prediction = model.predict(input_df)[0]
            
            # Display Prediction vs Actual
            col_a, col_b = st.columns(2)
            col_a.metric(label="Predicted Temperature (ML Model)", value=f"{ml_prediction:.2f} °C")
            col_b.metric(label="Actual Temperature (API Ground Truth)", value=f"{actual_temp} °C", delta=f"{(ml_prediction - actual_temp):.2f} °C Error")
            
            # 4. Data Visualization (Plotly)
            st.markdown("### 📊 Atmospheric Breakdown")
            
            # Create an interactive radar chart to visualize the live conditions
            categories = ['Humidity (%)', 'Wind Speed (km/h)', 'Pressure (Scaled)']
            # Scaling pressure down just so it fits nicely on a chart with the other metrics
            scaled_pressure = live_pressure / 10 
            
            fig = go.Figure(data=go.Scatterpolar(
              r=[live_humidity, live_wind, scaled_pressure],
              theta=categories,
              fill='toself',
              name='Live Conditions',
              marker_color='indigo'
            ))

            fig.update_layout(
              polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
              showlegend=False,
              margin=dict(l=20, r=20, t=20, b=20)
            )
            
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.error("Failed to retrieve live weather data from the API.")
    else:
        st.error("City not found. Please check your spelling.")