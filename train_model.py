import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import xgboost as xgb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import MeanSquaredError
import joblib

# Load dataset
df = pd.read_csv('spg.csv')

# Fix panel area and rating if missing
df['panel_area_m2'] = 1.6
df['panel_power_rating_Wp'] = 400

# Calculate power per m^2 for target
df['power_per_m2'] = (df['generated_power_kw'] * 1000) / df['panel_area_m2']

# Features for sequence model (LSTM)
feature_cols = [
    'temperature_2_m_above_gnd', 'relative_humidity_2_m_above_gnd',
    'wind_speed_10_m_above_gnd', 'total_cloud_cover_sfc',
    'shortwave_radiation_backwards_sfc', 'angle_of_incidence', 'zenith', 'azimuth'
]

target_col = 'power_per_m2'

df.fillna(method='ffill', inplace=True)

# Scale features and target for LSTM
feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

features = feature_scaler.fit_transform(df[feature_cols])
target = target_scaler.fit_transform(df[[target_col]])

# Sequence creation function for LSTM
def create_sequences(data, targets, seq_length=24):
    xs, ys = [], []
    for i in range(len(data)-seq_length):
        x_seq = data[i:i+seq_length]
        y_seq = targets[i+seq_length]
        xs.append(x_seq)
        ys.append(y_seq)
    return np.array(xs), np.array(ys)

X_lstm, y_lstm = create_sequences(features, target)

# Train/test split for LSTM
split_idx = int(0.8 * len(X_lstm))
X_train_lstm, X_val_lstm = X_lstm[:split_idx], X_lstm[split_idx:]
y_train_lstm, y_val_lstm = y_lstm[:split_idx], y_lstm[split_idx:]

# Existing LSTM model (unchanged)
model_lstm = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])),
    Dropout(0.2),
    LSTM(64),
    Dropout(0.2),
    Dense(1)
])
model_lstm.compile(optimizer='adam', loss=MeanSquaredError())
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model_lstm.fit(X_train_lstm, y_train_lstm, validation_data=(X_val_lstm, y_val_lstm),
               epochs=100, batch_size=32, callbacks=[early_stop])

model_lstm.save('model_lstm.h5')

# Prepare flat features for classical ML models and Feedforward NN
flat_features = features[:-24]
flat_target = target[24:].ravel()

X_train_flat, X_val_flat, y_train_flat, y_val_flat = train_test_split(
    flat_features, flat_target, test_size=0.2, random_state=42)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_flat, y_train_flat)
rf_preds = rf.predict(X_val_flat)
rf_rmse = np.sqrt(mean_squared_error(y_val_flat, rf_preds))
print(f'Random Forest RMSE: {rf_rmse}')
joblib.dump(rf, 'model_random_forest.joblib')

# XGBoost
xgbr = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
xgbr.fit(X_train_flat, y_train_flat)
xgb_preds = xgbr.predict(X_val_flat)
xgb_rmse = np.sqrt(mean_squared_error(y_val_flat, xgb_preds))
print(f'XGBoost RMSE: {xgb_rmse}')
joblib.dump(xgbr, 'model_xgboost.joblib')

# Feedforward Dense Neural Network
model_nn = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_flat.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(1)
])
model_nn.compile(optimizer='adam', loss=MeanSquaredError())

early_stop_nn = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model_nn.fit(X_train_flat, y_train_flat, validation_data=(X_val_flat, y_val_flat),
             epochs=100, batch_size=32, callbacks=[early_stop_nn])

model_nn.save('model_dense_nn.h5')

# RMSE evaluation for LSTM
val_preds_lstm = model_lstm.predict(X_val_lstm)
val_preds_lstm_inv = target_scaler.inverse_transform(val_preds_lstm)
y_val_lstm_inv = target_scaler.inverse_transform(y_val_lstm)
lstm_rmse = np.sqrt(mean_squared_error(y_val_lstm_inv, val_preds_lstm_inv))
print(f'LSTM Model RMSE: {lstm_rmse}')

# RMSE evaluation for Dense NN
val_preds_nn = model_nn.predict(X_val_flat)
val_preds_nn_inv = target_scaler.inverse_transform(val_preds_nn)
y_val_flat_inv = target_scaler.inverse_transform(y_val_flat.reshape(-1, 1))
nn_rmse = np.sqrt(mean_squared_error(y_val_flat_inv, val_preds_nn_inv))
print(f'Dense Neural Network RMSE: {nn_rmse}')

# Save the fitted scalers for use in forecasting
joblib.dump(feature_scaler, 'feature_scaler.save')
joblib.dump(target_scaler, 'target_scaler.save')
print("Feature and target scalers saved successfully.")

print('Training completed for all models.')
