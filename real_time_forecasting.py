import requests
import numpy as np
import pytz
import time
from datetime import datetime
import pvlib
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import MeanSquaredError
import joblib

# Load models and scalers
model_lstm = load_model('model_lstm.h5', custom_objects={'MeanSquaredError': MeanSquaredError})
feature_scaler = joblib.load('feature_scaler.save')
target_scaler = joblib.load('target_scaler.save')

rf_model = joblib.load('model_random_forest.joblib')
xgb_model = joblib.load('model_xgboost.joblib')
model_dense_nn = load_model('model_dense_nn.h5', custom_objects={'MeanSquaredError': MeanSquaredError})

# Constants
LAT, LON = 27.1166, 71.8101
TIMEZONE = 'Asia/Kolkata'
SEQUENCE_LENGTH = 24
PANEL_AREA_M2 = 1.6

feature_columns = [
    'temperature_2_m_above_gnd', 'relative_humidity_2_m_above_gnd',
    'wind_speed_10_m_above_gnd', 'total_cloud_cover_sfc',
    'shortwave_radiation_backwards_sfc', 'angle_of_incidence',
    'zenith', 'azimuth'
]

live_data = {feature: [] for feature in feature_columns}

def print_fetched_data_tabular_with_units(fetched_data):
    units = {
        'temperature_2_m_above_gnd': '°C',
        'relative_humidity_2_m_above_gnd': '%',
        'wind_speed_10_m_above_gnd': 'm/s',
        'total_cloud_cover_sfc': '%',
        'shortwave_radiation_backwards_sfc': 'W/m²',
        'angle_of_incidence': '°',
        'zenith': '°',
        'azimuth': '°'
    }
    headers = ["Feature", "Value"]
    rows = []
    for k, v in fetched_data.items():
        unit = units.get(k, '')
        rows.append((k, f"{v:.2f} {unit}"))
    col1_width = max(len(row[0]) for row in rows + [headers])
    col2_width = max(len(row[1]) for row in rows + [headers])
    print("\nFetched data summary:")
    print(f"{headers[0].ljust(col1_width)} | {headers[1].rjust(col2_width)}")
    print("-" * (col1_width + 3 + col2_width))
    for row in rows:
        print(f"{row[0].ljust(col1_width)} | {row[1].rjust(col2_width)}")
    print()

def fetch_live_data():
    now = datetime.now(pytz.timezone(TIMEZONE))
    url = (f'https://api.open-meteo.com/v1/forecast?latitude=27.6215&longitude=71.3180'
           f'&hourly=temperature_2m,relative_humidity_2m,windspeed_10m,cloudcover,shortwave_radiation'
           f'&timezone=Asia/Kolkata&forecast_days=1')

    resp = requests.get(url)
    resp.raise_for_status()
    data = resp.json()

    latest_idx = -1
    temp = data['hourly']['temperature_2m'][latest_idx]
    humidity = data['hourly']['relative_humidity_2m'][latest_idx]
    wind = data['hourly']['windspeed_10m'][latest_idx]
    cloud = data['hourly']['cloudcover'][latest_idx]
    radiation = data['hourly']['shortwave_radiation'][latest_idx]

    solpos = pvlib.solarposition.get_solarposition(now, LAT, LON)
    aoi = pvlib.irradiance.aoi(30, 180, solpos['zenith'], solpos['azimuth'])

    fetched_data = {
        'temperature_2_m_above_gnd': float(temp),
        'relative_humidity_2_m_above_gnd': float(humidity),
        'wind_speed_10_m_above_gnd': float(wind),
        'total_cloud_cover_sfc': float(cloud),
        'shortwave_radiation_backwards_sfc': float(radiation),
        'angle_of_incidence': float(aoi.values.item()),
        'zenith': float(solpos['zenith'].values.item()),
        'azimuth': float(solpos['azimuth'].values.item())
    }

    print_fetched_data_tabular_with_units(fetched_data)
    return fetched_data

def main_loop():
    print("Loaded models summary:")
    model_lstm.summary()
    model_dense_nn.summary()
    print("Collecting live data every 60 seconds...")

    while True:
        try:
            latest = fetch_live_data()
        except Exception as e:
            print(f"Error fetching live data: {e}")
            time.sleep(60)
            continue

        for feature in feature_columns:
            live_data[feature].append(latest[feature])
            if len(live_data[feature]) > SEQUENCE_LENGTH:
                live_data[feature].pop(0)

        if len(live_data['temperature_2_m_above_gnd']) < SEQUENCE_LENGTH:
            print(f"Data collected: {len(live_data['temperature_2_m_above_gnd'])}/{SEQUENCE_LENGTH} samples.")
            time.sleep(60)
            continue

        input_arr = np.array([live_data[col] for col in feature_columns]).T
        print(f"Input array shape before scaling: {input_arr.shape}")

        try:
            input_scaled = feature_scaler.transform(input_arr)
        except Exception as e:
            print(f"Error during feature scaling: {e}")
            time.sleep(60)
            continue

        input_scaled_seq = input_scaled.reshape(1, SEQUENCE_LENGTH, len(feature_columns))
        input_flat = input_scaled[-1].reshape(1, -1)
        
        if latest['zenith'] > 90:
            print("Night detected based on solar zenith — predicted power = 0.0 kW")
            pred_power_kw_lstm = pred_power_kw_rf = pred_power_kw_xgb = pred_power_kw_nn = 0.0
        else:
            try:
                pred_scaled_lstm = model_lstm.predict(input_scaled_seq)
                pred_power_per_m2_lstm = target_scaler.inverse_transform(pred_scaled_lstm)[0][0]
                pred_power_per_m2_lstm = max(0, min(pred_power_per_m2_lstm, 250))
                pred_power_kw_lstm = (pred_power_per_m2_lstm * PANEL_AREA_M2) / 1000
            except Exception as e:
                print(f"Error during LSTM prediction: {e}")
                pred_power_kw_lstm = None
                
            try:
                pred_rf = rf_model.predict(input_flat)[0]
                pred_power_kw_rf = (pred_rf * PANEL_AREA_M2) / 1000
            except Exception as e:
                print(f"Error during Random Forest prediction: {e}")
                pred_power_kw_rf = None
                
            try:
                pred_xgb = xgb_model.predict(input_flat)[0]
                pred_power_kw_xgb = (pred_xgb * PANEL_AREA_M2) / 1000
            except Exception as e:
                print(f"Error during XGBoost prediction: {e}")
                pred_power_kw_xgb = None
                
            try:
                pred_scaled_nn = model_dense_nn.predict(input_flat)
                pred_power_per_m2_nn = target_scaler.inverse_transform(pred_scaled_nn)[0][0]
                pred_power_per_m2_nn = max(0, min(pred_power_per_m2_nn, 250))
                pred_power_kw_nn = (pred_power_per_m2_nn * PANEL_AREA_M2) / 1000
            except Exception as e:
                print(f"Error during Dense NN prediction: {e}")
                pred_power_kw_nn = None

        now = datetime.now(pytz.timezone(TIMEZONE))
        print(f"\nPrediction at {now.strftime('%Y-%m-%d %H:%M:%S')}:")
        print(f"LSTM model predicted power: {pred_power_kw_lstm if pred_power_kw_lstm is not None else 'Error'} kW")
        print(f"Random Forest model predicted power: {pred_power_kw_rf if pred_power_kw_rf is not None else 'Error'} kW")
        print(f"XGBoost model predicted power: {pred_power_kw_xgb if pred_power_kw_xgb is not None else 'Error'} kW")
        print(f"Dense NN model predicted power: {pred_power_kw_nn if pred_power_kw_nn is not None else 'Error'} kW")

        time.sleep(10)

if __name__ == "__main__":
    main_loop()
