# goodplaces.py
import json
import requests
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import folium
from folium.plugins import HeatMap, MarkerCluster
from concurrent.futures import ThreadPoolExecutor

# Configuration
WEATHER_API_KEY = "YOUR_OPENWEATHERMAP_API_KEY"
MAX_WORKERS = 5
SONITUS_CREDS = {'username': 'dublincityapi', 'password': 'Xpa5vAQ9ki'}

def load_sensors(filepath):
    """Load sensors with enhanced validation"""
    with open(filepath) as f:
        sensors = json.load(f)
    
    valid_sensors = []
    for sensor in sensors:
        try:
            valid_sensors.append({
                'lat': float(sensor['latitude']),
                'lon': float(sensor['longitude']),
                'type': 'air' if 'Air' in sensor.get('label', '') else 'noise',
                'label': sensor.get('label', 'Unnamed Sensor'),
                'serial': sensor.get('serial', None),
                'last_updated': sensor.get('last_calibrated', '')
            })
        except (KeyError, ValueError) as e:
            print(f"Invalid sensor data: {e}")
            continue
    return valid_sensors

def get_noise_level(monitor_id):
    """Get noise data with serial validation"""
    if not monitor_id:
        return None  # Skip invalid serials
    
    try:
        end = int(pd.Timestamp.now().timestamp())
        start = end - 86400
        response = requests.get(
            'https://data.smartdublin.ie/sonitus-api/api/noise-averages',
            params={**SONITUS_CREDS, 'monitor': monitor_id, 'start': start, 'end': end}
        )
        if response.status_code == 200:
            return np.mean(list(response.json().get('averages', {}).values()))
    except Exception as e:
        print(f"Noise API error: {e}")
    return None

def fetch_environment_data(sensor):
    """Fetch data with comprehensive error handling"""
    base_data = {
        'lat': sensor['lat'],
        'lon': sensor['lon'],
        'type': sensor['type'],
        'label': sensor['label']
    }
    
    # AQI Data
    try:
        aqi_response = requests.get(
            "http://api.openweathermap.org/data/2.5/air_pollution",
            params={'lat': sensor['lat'], 'lon': sensor['lon'], 'appid': WEATHER_API_KEY},
            timeout=10
        )
        aqi_data = aqi_response.json()
        aqi = aqi_data.get('list', [{}])[0].get('main', {}).get('aqi', 0)
    except Exception as e:
        print(f"AQI Error: {e}")
        aqi = 0

    # Weather Data
    try:
        weather_response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={'lat': sensor['lat'], 'lon': sensor['lon'], 
                    'units': 'metric', 'appid': WEATHER_API_KEY},
            timeout=10
        )
        weather_data = weather_response.json()
        temp = weather_data.get('main', {}).get('temp', 0)
        humidity = weather_data.get('main', {}).get('humidity', 0)
    except Exception as e:
        print(f"Weather Error: {e}")
        temp = 0
        humidity = 0

    # Noise Data
    noise = 65  # Default urban noise
    if sensor['type'] == 'noise' and sensor.get('serial'):
        try:
            noise_level = get_noise_level(sensor['serial'])
            if noise_level is not None:
                noise = max(30, min(noise_level, 120))
        except Exception as e:
            print(f"Noise Error: {e}")

    return {
        'aqi': aqi,
        'temp': temp,
        'humidity': humidity,
        'noise': noise,
        **base_data
    }

def cluster_sensors(sensors):
    """Enhanced clustering with quality labels"""
    df = pd.DataFrame(sensors)
    
    # Data validation
    df = df.dropna(subset=['lat', 'lon'])
    df = df[(df['aqi'].between(0, 5)) & 
            (df['noise'].between(30, 120)) &
            (df['humidity'].between(0, 100))]
    
    # Feature scaling
    features = df[['aqi', 'temp', 'humidity', 'noise']]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    
    # Dynamic cluster sizing
    n_unique = len(pd.DataFrame(scaled_features).drop_duplicates())
    n_clusters = min(3, n_unique)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df['cluster'] = kmeans.fit_predict(scaled_features)
    
    # Quality labeling
    cluster_quality = df.groupby('cluster')['aqi'].mean().sort_values()
    df['quality_label'] = pd.cut(
        df['cluster'].map({k: i for i, k in enumerate(cluster_quality.index)}),
        bins=3, 
        labels=['good', 'better', 'bad']
    )
    
    return df

def create_interactive_map(df):
    """Generate map with validated columns"""
    m = folium.Map(location=[df['lat'].mean(), df['lon'].mean()], zoom_start=12)
    
    # Cluster markers
    marker_cluster = MarkerCluster().add_to(m)
    
    for _, row in df.iterrows():
        popup = folium.Popup(
            f"<b>{row['label']}</b><br>"
            f"AQI: {row['aqi']}<br>"
            f"Noise: {row['noise']:.1f} dB<br>"
            f"Temp: {row['temp']}°C<br>"
            f"Quality: {row['quality_label']}"
        )
        
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=8,
            color='red' if row['quality_label'] == 'bad' else 
                 'orange' if row['quality_label'] == 'better' else 'green',
            fill=True,
            fill_opacity=0.5,
            popup=popup
        ).add_to(marker_cluster)
    
    # Heatmap
    heat_data = df[['lat', 'lon', 'aqi']].values.tolist()
    HeatMap(heat_data, radius=25, blur=15).add_to(m)
    
    return m

def main():
    sensors = load_sensors('./data/locator.json')
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(executor.map(fetch_environment_data, sensors))
    
    df = cluster_sensors(results)
    
    print(f"""
    Data Quality Report:
    - Sensors analyzed: {len(df)}
    - AQI range: {df['aqi'].min()} - {df['aqi'].max()}
    - Noise range: {df['noise'].min()} - {df['noise'].max()}
    """)
    
    m = create_interactive_map(df)
    m.save('environment_quality_map.html')

if __name__ == '__main__':
    main()
