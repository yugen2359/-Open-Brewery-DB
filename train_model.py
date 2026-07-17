import requests
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

print("Fetching data from REST Countries Archive...")
# Pointing to a static backup of the v3.1 dataset
url = "https://gist.githubusercontent.com/ejirocodes/f682b045d23a42f14e232d72ba4ac5e3/raw"
response = requests.get(url)

if response.status_code != 200:
    print(f"Error! Status Code: {response.status_code}")
else:
    data = response.json()
    
    parsed_data = []
    for country in data:
        if isinstance(country, dict):
            region = country.get("region", "Unknown")
            population = country.get("population", 0)
            area = country.get("area", 0)
            num_languages = len(country.get("languages", {}))
            
            if region != "Unknown" and population > 0 and area > 0:
                parsed_data.append({
                    "region": region,
                    "population": population,
                    "area": area,
                    "num_languages": num_languages
                })

    df = pd.DataFrame(parsed_data)
    print(f"Data processed! Training model on {len(df)} countries...")

    X = df[['population', 'area', 'num_languages']]
    y = df['region']

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    joblib.dump(model, "country_classifier.pkl")
    print("Success! Model saved as country_classifier.pkl")
