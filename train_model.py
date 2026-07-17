import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib

# 1. Generate fake weather data for speed
np.random.seed(42)
data = pd.DataFrame({
    'humidity': np.random.uniform(30, 90, 100),
    'wind_speed': np.random.uniform(0, 30, 100),
    'pressure': np.random.uniform(1000, 1025, 100),
    'temperature': np.random.uniform(10, 35, 100) # What we want to predict
})

X = data[['humidity', 'wind_speed', 'pressure']]
y = data['temperature']

# 2. Train a simple Random Forest model
model = RandomForestRegressor()
model.fit(X, y)

# 3. Save the model so Streamlit can use it
joblib.dump(model, 'weather_model.pkl')
print("Model trained and saved as weather_model.pkl!")