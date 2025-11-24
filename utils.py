# utils.py
import pandas as pd
from sklearn.preprocessing import StandardScaler

def prepare_training_data(sensor_data):
    """Process raw sensor data for model training"""
    df = pd.DataFrame(sensor_data)
    
    # Clean data
    df = df.dropna(subset=['lat', 'lon'])
    df = df[(df['aqi'].between(0, 5)) & 
            (df['noise'].between(30, 120)) &
            (df['humidity'].between(0, 100))]
    
    # Feature scaling
    scaler = StandardScaler()
    features = scaler.fit_transform(df[['aqi', 'temp', 'humidity', 'noise']])
    
    return df, features, scaler
def temporal_preprocessing(df):
    df = df.sort_values('timestamp').set_index('timestamp')
    return df.rolling('24H').mean().dropna()  # 24h rolling features