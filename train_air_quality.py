from tcn_air_quality import AirQualityTCN
import pandas as pd
from datetime import datetime, timedelta
import requests
import time

def fetch_historical_air_quality(lat, lon, days=30):
    """Fetch historical air quality data from OpenWeather API"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    data = []
    current_date = start_date
    
    while current_date <= end_date:
        try:
            start_ts = int(current_date.timestamp())
            end_ts = int((current_date + timedelta(days=1)).timestamp())
            
            response = requests.get(
                'http://api.openweathermap.org/data/2.5/air_pollution/history',
                params={
                    'lat': lat,
                    'lon': lon,
                    'start': start_ts,
                    'end': end_ts,
                    'appid': 'YOUR_OPENWEATHERMAP_API_KEY'
                }
            )
            
            if response.status_code == 200:
                data.extend(response.json()['list'])
                print(f"Fetched data for {current_date.strftime('%Y-%m-%d')}")
            else:
                print(f"Error {response.status_code} for {current_date.strftime('%Y-%m-%d')}")
            
            time.sleep(1.2)  # Respect API rate limits
            current_date += timedelta(days=1)
            
        except Exception as e:
            print(f"Error processing {current_date}: {str(e)}")
            continue
    
    # Create DataFrame with proper data types
    return pd.DataFrame([{
        'dt': item['dt'],
        'latitude': lat,
        'longitude': lon,
        'aqi': item['main']['aqi'],
        **item['components']
    } for item in data])

def main():
    # Dublin coordinates
    LAT = 53.349805
    LON = -6.260310
    
    print("Fetching historical air quality data...")
    historical_data = fetch_historical_air_quality(LAT, LON, days=30)
    
    if not historical_data.empty:
        print("\nPreprocessing data...")
        model = AirQualityTCN()
        processed_data = model.preprocess_data(historical_data)
        
        print("\nTraining model...")
        model.train(processed_data)
        print("Model trained and weights saved")
    else:
        print("No data available for training")

if __name__ == '__main__':
    main()
