import json
import numpy as np
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

WEATHER_API_KEY = "YOUR_OPENWEATHERMAP_API_KEY"
SONITUS_CREDS = {'username': 'dublincityapi', 'password': 'Xpa5vAQ9ki'}

def load_sensors(filepath):
    """Load and validate sensor data from JSON file"""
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
                'serial': sensor.get('serial', None)
            })
        except (KeyError, ValueError) as e:
            print(f"Invalid sensor data: {e}")
            continue
    return valid_sensors

def fetch_sensor_data(sensors, max_workers=5):
    """Fetch environment data for multiple sensors in parallel"""
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_fetch_single_sensor, sensors))
    return pd.DataFrame(results)

def _fetch_single_sensor(sensor):
    """Fetch data for a single sensor"""
    base_data = {
        'lat': sensor['lat'],
        'lon': sensor['lon'],
        'type': sensor['type'],
        'label': sensor['label']
    }
    
    try:
        aqi_data = requests.get(
            "http://api.openweathermap.org/data/2.5/air_pollution",
            params={'lat': sensor['lat'], 'lon': sensor['lon'], 'appid': WEATHER_API_KEY},
            timeout=10
        ).json()
        aqi = aqi_data.get('list', [{}])[0].get('main', {}).get('aqi', 0)
    except Exception as e:
        print(f"AQI Error: {e}")
        aqi = 0

    try:
        weather_data = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={'lat': sensor['lat'], 'lon': sensor['lon'], 
                    'units': 'metric', 'appid': WEATHER_API_KEY},
            timeout=10
        ).json()
        temp = weather_data.get('main', {}).get('temp', 0)
        humidity = weather_data.get('main', {}).get('humidity', 0)
    except Exception as e:
        print(f"Weather Error: {e}")
        temp = 0
        humidity = 0

    noise = 65  # Default urban noise
    if sensor['type'] == 'noise' and sensor.get('serial'):
        try:
            noise = get_noise_level(sensor['serial'])
        except Exception as e:
            print(f"Noise Error: {e}")

    return {
        'aqi': aqi,
        'temp': temp,
        'humidity': humidity,
        'noise': noise,
        **base_data
    }

def get_noise_level(monitor_id):
    """Get noise data from Sonitus API"""
    if not monitor_id: return 65
    
    try:
        end = int(pd.Timestamp.now().timestamp())
        start = end - 86400
        response = requests.get(
            'https://data.smartdublin.ie/sonitus-api/api/noise-averages',
            params={**SONITUS_CREDS, 'monitor': monitor_id, 'start': start, 'end': end}
        )
        if response.status_code == 200:
            return max(30, min(np.mean(list(response.json().get('averages', {}).values())), 120))
    except Exception as e:
        print(f"Noise API error: {e}")
    return 65
