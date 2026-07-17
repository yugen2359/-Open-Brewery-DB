import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# --- Page Configuration ---
st.set_page_config(page_title="Business Strategy Classifier", layout="wide")
st.title("🏭 Market Strategy & Business Model Classifier")
st.markdown("This decision-support tool analyzes geographical coordinates and brand features to recommend the optimal brewery business model for a given market.")

# --- Load the Model ---
@st.cache_resource
def load_model():
    try:
        return joblib.load("business_classifier.pkl")
    except FileNotFoundError:
        return None

model = load_model()

# --- UI Sidebar: User Input ---
st.sidebar.header("Market Entry Parameters")
st.sidebar.markdown("Input proposed business metrics:")

# Defaulting to a central US coordinate (Denver, Colorado area)
latitude = st.sidebar.number_input("Market Latitude", min_value=-90.0, max_value=90.0, value=39.7392, format="%.4f")
longitude = st.sidebar.number_input("Market Longitude", min_value=-180.0, max_value=180.0, value=-104.9903, format="%.4f")
brand_name = st.sidebar.text_input("Proposed Brand Name", value="Apex Data Brewing Co.")

name_length = len(brand_name)

# --- Main Application Logic ---
if model:
    st.markdown("### 🤖 Algorithmic Recommendation")
    
    # Format data for inference
    input_df = pd.DataFrame([[longitude, latitude, name_length]], columns=['longitude', 'latitude', 'name_length'])
    
    # Generate direct prediction
    prediction = model.predict(input_df)[0]
    
    st.success(f"**Primary Model Recommendation:** Based on historical market data, the optimal business structure is: **{prediction.upper()}**")
    
    # --- Advanced Analytics: Probability Distribution ---
    st.markdown("### 📊 Market Viability Distribution")
    st.markdown("The chart below displays the confidence breakdown across all evaluated business models.")
    
    # Get probabilities for each class
    probabilities = model.predict_proba(input_df)[0]
    classes = model.classes_
    
    # Map probabilities to a DataFrame for Plotly
    prob_df = pd.DataFrame({
        'Business Model': classes,
        'Probability': probabilities
    }).sort_values(by='Probability', ascending=True) # Sort for a clean horizontal bar chart
    
    # Create an interactive horizontal bar chart
    fig = px.bar(
        prob_df, 
        x='Probability', 
        y='Business Model', 
        orientation='h',
        color='Probability',
        color_continuous_scale='Teal',
        text_auto='.1%'
    )
    
    fig.update_layout(
        xaxis_title="Confidence / Viability Score",
        yaxis_title="Brewery Type",
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)

else:
    st.error("Model architecture not found. Please execute the data engineering script (train_model.py) first.")
