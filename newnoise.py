# noise_prediction_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import folium
from folium.plugins import FloatImage
import json
from datetime import datetime, timedelta
import plotly.express as px

from predict_noise import prepare_data

# Fixed feature columns list
FEATURES = ['latitude', 'longitude', 'hour', 'day_of_week', 'month']
TARGET = 'laeq'

def calculate_statistics(data):
    stats = {}
    
    # Basic stats
    stats['avg_laeq'] = data['laeq'].mean()
    stats['max_lafmax'] = data['lafmax'].max()
    stats['peak_hour'] = data.groupby('hour')['laeq'].mean().idxmax()
    stats['noisiest_sensor'] = data.groupby('label')['laeq'].mean().idxmax()
    
    # Compliance stats
    stats['who_day_violations'] = (data['laeq'] > 55).mean() * 100
    stats['who_night_violations'] = ((data['hour'].between(23, 4)) & (data['laeq'] > 45)).mean() * 100
    
    # Frequency analysis
    stats['low_freq_ratio'] = (data['lceq'] / data['laeq']).mean()
    
    # Event analysis
    stats['peak_events'] = (data['lafmax'] > 75).sum()
    
    return stats

def create_statistics_panel(stats):
    html = f"""
    <h4>Noise Statistics</h4>
    <div style="font-size:12px">
        <b>Average LAeq:</b> {stats['avg_laeq']:.1f} dB<br>
        <b>Max LAFmax:</b> {stats['max_lafmax']:.1f} dB<br>
        <b>Peak Hour:</b> {stats['peak_hour']}:00<br>
        <b>Noisiest Sensor:</b> {stats['noisiest_sensor']}<br>
        <b>WHO Day Violations:</b> {stats['who_day_violations']:.1f}%<br>
        <b>WHO Night Violations:</b> {stats['who_night_violations']:.1f}%<br>
        <b>Low Frequency Ratio:</b> {stats['low_freq_ratio']:.2f}<br>
        <b>Loud Events (>75dB):</b> {stats['peak_events']}
    </div>
    
    <h4>Hourly Pattern</h4>
    <div id="hourly-plot"></div>
    
    <h4>Sensor Comparison</h4>
    <div id="sensor-plot"></div>
    """
    return html

def train_models(data):
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Neural Network': MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=1000, random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        results[name] = {'model': model, 'rmse': rmse, 'mae': mae}
        print(f"{name} RMSE: {rmse:.2f} dB, MAE: {mae:.2f} dB")
    
    return results
def generate_ensemble_predictions(models, data):
    last_date = data['timestamp'].max()
    next_day = last_date + timedelta(days=1)
    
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
    
    # Initialize weighted column
    pred_df['weighted'] = 0
    
    # Generate predictions from all models
    for name, model in models.items():
        pred_df[f'pred_{name}'] = model['model'].predict(pred_df[FEATURES])  # Use FEATURES constant
    
    # Create weighted average prediction
    total_rmse = sum(1/m['rmse'] for m in models.values())
    for name in models:
        pred_df['weighted'] += pred_df[f'pred_{name}'] * (1/models[name]['rmse'])/total_rmse
    
    return pred_df

def create_dashboard(predictions, stats, data):
    m = folium.Map(location=[53.3498, -6.2603], zoom_start=12, tiles='cartodbpositron')
    
    # Create statistics panel
    stats_html = create_statistics_panel(stats)
    folium.map.Marker(
        [53.45, -6.15],
        icon=folium.DivIcon(
            icon_size=(300, 400),
            icon_anchor=(0, 0),
            html=f'<div style="background: white; padding: 10px; border-radius: 5px; box-shadow: 0 1px 4px rgba(0,0,0,0.2); width: 300px;">{stats_html}</div>'
        )
    ).add_to(m)
    
    # Create hourly trend plot
    hourly_data = data.groupby('hour')['laeq'].mean().reset_index()
    fig = px.line(hourly_data, x='hour', y='laeq', title='Average Hourly Noise Level')
    fig.update_layout(height=200, width=280, margin=dict(l=20, r=20, t=40, b=20))
    plot_html = fig.to_html(full_html=False)
    m.get_root().html.add_child(folium.Element(f"""
        <div style="position: fixed; top: 220px; left: 10px; width: 300px; z-index: 1000; background: white; padding: 10px; border-radius: 5px; box-shadow: 0 1px 4px rgba(0,0,0,0.2);">
            {plot_html}
        </div>
    """))
    
    # Create sensor comparison plot
    sensor_data = data.groupby('label')['laeq'].mean().reset_index()
    fig = px.bar(sensor_data, x='label', y='laeq', title='Average Noise by Sensor')
    fig.update_layout(height=200, width=280, margin=dict(l=20, r=20, t=40, b=20))
    plot_html = fig.to_html(full_html=False)
    m.get_root().html.add_child(folium.Element(f"""
        <div style="position: fixed; top: 440px; left: 10px; width: 300px; z-index: 1000; background: white; padding: 10px; border-radius: 5px; box-shadow: 0 1px 4px rgba(0,0,0,0.2);">
            {plot_html}
        </div>
    """))
    
    # Add prediction markers
    for idx, row in predictions.iterrows():
        popup_text = f"""
        <div style="width: 200px;">
            <b>{row['label']}</b><br>
            <table>
                <tr><td>Time:</td><td>{row['hour']:02d}:00</td></tr>
                <tr><td>Predicted dB:</td><td>{row['weighted']:.1f}</td></tr>
                <tr><td>RF:</td><td>{row['pred_Random Forest']:.1f}</td></tr>
                <tr><td>GB:</td><td>{row['pred_Gradient Boosting']:.1f}</td></tr>
                <tr><td>NN:</td><td>{row['pred_Neural Network']:.1f}</td></tr>
            </table>
        </div>
        """
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=8,
            popup=folium.Popup(popup_text, max_width=250),
            color='#3186cc',
            fill=True,
            fill_color='#3186cc'
        ).add_to(m)
    
    m.save('noise_dashboard.html')
    print("Interactive dashboard saved to noise_dashboard.html")

def main(csv_path, json_path):
    data = prepare_data(csv_path, json_path)
    stats = calculate_statistics(data)
    models = train_models(data)
    predictions = generate_ensemble_predictions(models, data)
    create_dashboard(predictions, stats, data)

if __name__ == '__main__':
    CSV_PATH = 'combined_output.csv'
    JSON_PATH = './data/noise.json'
    main(CSV_PATH, JSON_PATH)
