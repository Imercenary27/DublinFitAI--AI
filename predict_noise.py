# noise_prediction_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import folium
import json
from datetime import datetime, timedelta

def prepare_data(csv_path, json_path):
    # Load and merge datasets
    df = pd.read_csv("combined_output.csv")
    with open("./data/noise.json") as f:
        sensors = json.load(f)
    
    df = pd.read_csv(csv_path).rename(columns={'datetime': 'timestamp'})
    
    with open(json_path) as f:
        sensors = json.load(f)
    
    # Process sensor data
    sensor_df = pd.DataFrame(sensors)
    sensor_df = sensor_df[['serial_number', 'latitude', 'longitude', 'label']]
    sensor_df = sensor_df[sensor_df['latitude'] != ''].dropna()
    
    # Convert numeric columns
    sensor_df['latitude'] = pd.to_numeric(sensor_df['latitude'])
    sensor_df['longitude'] = pd.to_numeric(sensor_df['longitude'])
    
    # Merge data
    merged = pd.merge(df, sensor_df,
                     left_on='monitor_id', 
                     right_on='serial_number',
                     how='inner')
    
    # Feature engineering
    merged['timestamp'] = pd.to_datetime(merged['timestamp'])
    merged['hour'] = merged['timestamp'].dt.hour
    merged['day_of_week'] = merged['timestamp'].dt.dayofweek
    merged['month'] = merged['timestamp'].dt.month
    
    return merged

def train_model(data):
    # Prepare features and target
    features = ['latitude', 'longitude', 'hour', 'day_of_week', 'month']
    target = 'laeq'  # Using LAeq as target variable
    
    # Filter and split data
    X = data[features].apply(pd.to_numeric)
    y = data[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"Model RMSE: {rmse:.2f} dB")
    
    return model

def generate_predictions(model, data):
    # Generate next day predictions
    last_date = data['timestamp'].max()
    next_day = last_date + timedelta(days=1)
    
    # Create prediction grid
    prediction_data = []
    for sensor in data.groupby(['serial_number', 'latitude', 'longitude', 'label']):
        for hour in range(24):
            prediction_data.append({
                'latitude': sensor[0][1],
                'longitude': sensor[0][2],
                'hour': hour,
                'day_of_week': next_day.weekday(),
                'month': next_day.month,
                'label': sensor[0][3],
                'serial_number': sensor[0][0]
            })
    
    pred_df = pd.DataFrame(prediction_data)
    pred_df['predicted_dB'] = model.predict(pred_df[['latitude', 'longitude', 'hour', 
                                                    'day_of_week', 'month']])
    
    return pred_df

def create_prediction_map(predictions):
    # Create base map
    m = folium.Map(location=[53.3498, -6.2603], zoom_start=12)
    
    # Add prediction markers
    for idx, row in predictions.iterrows():
        popup_text = f"""
        Sensor: {row['label']}<br>
        Predicted dB: {row['predicted_dB']:.1f}<br>
        Time: {row['hour']:02d}:00<br>
        Date: {datetime.now().date() + timedelta(days=1)}
        """
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=8,
            popup=popup_text,
            color='#3186cc',
            fill=True,
            fill_color='#3186cc'
        ).add_to(m)
    
    # Save map
    m.save('noise_predictions_map.html')
    print("Prediction map saved to noise_predictions_map.html")

def main(csv_path, json_path):
    # Data preparation
    data = prepare_data(csv_path, json_path)
    
    # Model training
    model = train_model(data)
    
    # Generate predictions
    predictions = generate_predictions(model, data)
    
    # Create visualization
    create_prediction_map(predictions)

if __name__ == '__main__':
    # Update these paths as needed
    CSV_PATH = 'combined_output.csv'
    JSON_PATH = './data/noise.json'
    
    main(CSV_PATH, JSON_PATH)
