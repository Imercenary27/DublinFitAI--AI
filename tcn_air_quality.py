import os
import pandas as pd
import numpy as np
from keras.models import Sequential
from keras.layers import Conv1D, BatchNormalization, ReLU, Dense, Input
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta

import tensorflow as tf

class AirQualityTCN:
    def __init__(self, time_steps=24, features=13):
        self.time_steps = time_steps
        self.scaler = StandardScaler()
        self.model = self.build_model((time_steps, features))
        self.weights_path = os.path.abspath('air_quality_tcn.h5')

    def build_model(self, input_shape):
        model = Sequential([
            Input(shape=input_shape),
            Conv1D(64, 3, padding='causal', dilation_rate=1),
            BatchNormalization(),
            ReLU(),
            Conv1D(128, 3, padding='causal', dilation_rate=2),
            BatchNormalization(),
            ReLU(),
            Conv1D(256, 3, padding='causal', dilation_rate=4),
            BatchNormalization(),
            ReLU(),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def preprocess_data(self, df):
        if 'dt' in df.columns:
            df['timestamp'] = pd.to_datetime(df['dt'], unit='s')
    # Rename columns if needed
        if 'dt' in df.columns and 'latitude' not in df.columns:
            # Convert API response format
            df['timestamp'] = pd.to_datetime(df['dt'], unit='s')
            
            # Handle column name differences
            if 'lat' in df.columns:
                df['latitude'] = df['lat']
                df['longitude'] = df['lon']
        
        df = df.sort_values('timestamp')
        
        # Feature engineering
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month

        # Ensure all required features exist
        required_features = [
            'latitude', 'longitude', 'hour', 'day_of_week', 'month',
            'aqi', 'pm2_5', 'pm10', 'co', 'no', 'no2', 'o3', 'so2', 'nh3'
        ]
        
        for feature in required_features:
            if feature not in df.columns:
                df[feature] = 0  # Default value
        
        # Select and order features
        features = df[required_features]
        
        # Scale features
        scaled = self.scaler.fit_transform(features)
        return self.create_sequences(scaled)

    def create_sequences(self, data):
        return np.array([
            data[i-self.time_steps:i] 
            for i in range(self.time_steps, len(data))
        ])

    def train(self, data, epochs=50):
        X = data[:, :, :-1]  # All features except AQI
        y = data[:, -1, 4]   # AQI at position 4 in feature array
        self.model.fit(X, y, epochs=epochs, validation_split=0.2, verbose=1)
        self.model.save_weights(self.weights_path)
        callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(self.weights_path, save_best_only=True)
    ]
    
    # Save history object
        history = self.model.fit(
            X, y, 
            epochs=epochs, 
            validation_split=0.2, 
            verbose=1,
            callbacks=callbacks
        )
        # Calculate and print final metrics
        final_train_loss = history.history['loss'][-1]
        final_val_loss = history.history['val_loss'][-1]
        print(f"Final training MSE: {final_train_loss:.4f}")
        print(f"Final validation MSE: {final_val_loss:.4f}")
        print(f"Final validation RMSE: {np.sqrt(final_val_loss):.4f}")
        
        return history

    def load_weights(self):
        if os.path.exists(self.weights_path):
            self.model.load_weights(self.weights_path)
            print("Loaded pre-trained weights")
        else:
            raise FileNotFoundError("No trained weights found. Train model first.")
