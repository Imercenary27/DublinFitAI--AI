import json
import requests
import pandas as pd
from datetime import datetime, timedelta
import time

SONITUS_API = "https://data.smartdublin.ie/sonitus-api/api/data"
CREDENTIALS = {'username': 'dublincityapi', 'password': 'Xpa5vAQ9ki'}

def get_daily_1pm_data(monitor_id, date):
    """Get data around 1 PM for a specific date"""
    try:
        # Create datetime for 1 PM
        target_time = datetime(date.year, date.month, date.day, 13, 0, 0)
        start_ts = int(target_time.timestamp())
        end_ts = start_ts + 3600  # 1 hour window
        
        response = requests.get(
            SONITUS_API,
            params={
                **CREDENTIALS,
                'monitor': monitor_id,
                'start': start_ts,
                'end': end_ts
            },
            timeout=15
        )
        
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list) and len(data) > 0:
                # Extract laeq values between 13:00 and 14:00
                values = [entry.get('laeq') for entry in data if entry.get('laeq') is not None]
                return sum(values)/len(values) if values else None
        return None
    except Exception as e:
        print(f"Error processing {monitor_id} on {date}: {str(e)}")
        return None

def main():
    # Load monitor data from noise.json
    with open('./data/noise.json') as f:
        monitors = json.load(f)
    
    # Create date range (past 30 days from today)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    dates = [end_date - timedelta(days=i) for i in range(30)][::-1]  # Oldest first
    
    # Prepare dataframe
    columns = ['Monitor_ID', 'Latitude', 'Longitude', 'Label'] + [f'Day_{i+1}' for i in range(30)]
    df = pd.DataFrame(columns=columns)
    
    for monitor in monitors:
        try:
            if not all([monitor.get('serial_number'),
                        monitor.get('latitude'),
                        monitor.get('longitude')]):
                continue
            
            monitor_data = {
                'Monitor_ID': monitor['serial_number'],
                'Latitude': monitor['latitude'],
                'Longitude': monitor['longitude'],
                'Label': monitor['label']
            }
            
            print(f"Processing {monitor['label']}...")
            daily_values = []
            
            for date in dates:
                avg = get_daily_1pm_data(monitor['serial_number'], date)
                daily_values.append(avg)
                time.sleep(0.5)  # Rate limiting
                print(f"  {date.strftime('%Y-%m-%d')}: {avg or 'No Data'}")
            
            # Add to dataframe
            df.loc[len(df)] = {
                **monitor_data,
                **{f'Day_{i+1}': val for i, val in enumerate(daily_values)}
            }
            
        except Exception as e:
            print(f"Skipping monitor {monitor['serial_number']}: {str(e)}")
    
    # Save to CSV with current date in filename
    filename = f"noise_1pm_daily_{datetime.now().strftime('%Y%m%d')}.csv"
    df.to_csv(filename, index=False)
    print(f"Data saved to {filename}")

if __name__ == '__main__':
    main()
