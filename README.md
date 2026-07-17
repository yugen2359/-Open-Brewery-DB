# 🏭 Market Strategy & Business Model Classifier

An end-to-end Machine Learning pipeline and decision-support dashboard designed to predict the optimal brewery business model based on geographic and brand features. 

## Features
- **Dynamic Data Engineering:** Autonomously paginates and extracts thousands of live business records from the Open Brewery DB API.
- **Strategic ML Pipeline:** Utilizes a `RandomForestClassifier` with class-weight balancing to deliver accurate market viability probabilities.
- **Interactive Business Intelligence:** Built with Streamlit and Plotly to translate raw algorithmic outputs into actionable, real-time strategic insights.

## How to Run Locally
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Train the model: `python train_model.py`
4. Launch the dashboard: `streamlit run app.py`
