import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, LSTM, Dropout, Input
import matplotlib.pyplot as plt

# Load the Walmart dataset
data = pd.read_csv('Walmart Dataset.csv')  # Use the Walmart dataset
data['Date'] = pd.to_datetime(data['Date'])
data.set_index('Date', inplace=True)

# We will use 'Close' for prediction
data = data[['Close']]

# Normalize the data
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Sequence length (look_back)
look_back = 10

# Function to create sequences
def create_sequences(data, look_back):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back])
        y.append(data[i + look_back])
    return np.array(X), np.array(y)

# Prepare sequences
X, y = create_sequences(data_scaled, look_back)

# Train-test split
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Define the RNN model
rnn_model = Sequential([
    Input(shape=(look_back, 1)),  # Define the input explicitly
    SimpleRNN(50, activation='relu'),
    Dropout(0.2),
    Dense(1)
])

# Compile the RNN model
rnn_model.compile(optimizer='adam', loss='mse')

# Train the RNN model
print("\nTraining RNN Model\n" + "=" * 30)
rnn_history = rnn_model.fit(
    X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test), verbose=1
)

# Define the LSTM model
lstm_model = Sequential([
    Input(shape=(look_back, 1)),  # Define the input explicitly
    LSTM(50, activation='relu', return_sequences=True),
    Dropout(0.2),
    LSTM(50, activation='relu'),
    Dropout(0.2),
    Dense(1)
])

# Compile the LSTM model
lstm_model.compile(optimizer='adam', loss='mse')

# Train the LSTM model
print("\nTraining LSTM Model\n" + "=" * 30)
lstm_history = lstm_model.fit(
    X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=1
)

# Predictions for RNN and LSTM
rnn_predictions = rnn_model.predict(X_test)
lstm_predictions = lstm_model.predict(X_test)

# Inverse transform predictions and test data
rnn_predictions = scaler.inverse_transform(rnn_predictions)
lstm_predictions = scaler.inverse_transform(lstm_predictions)
y_test_actual = scaler.inverse_transform(y_test)

# Calculate metrics
rnn_rmse = np.sqrt(mean_squared_error(y_test_actual, rnn_predictions))
rnn_mae = mean_absolute_error(y_test_actual, rnn_predictions)
rnn_r2 = r2_score(y_test_actual, rnn_predictions)

lstm_rmse = np.sqrt(mean_squared_error(y_test_actual, lstm_predictions))
lstm_mae = mean_absolute_error(y_test_actual, lstm_predictions)
lstm_r2 = r2_score(y_test_actual, lstm_predictions)

# Print metrics
print("RNN Metrics:")
print(f"RMSE: {rnn_rmse}")
print(f"MAE: {rnn_mae}")
print(f"R^2 Score: {rnn_r2}")

print("\nLSTM Metrics:")
print(f"RMSE: {lstm_rmse}")
print(f"MAE: {lstm_mae}")
print(f"R^2 Score: {lstm_r2}")

# Plot loss for RNN and LSTM
plt.figure(figsize=(14, 7))
plt.subplot(1, 2, 1)
plt.plot(rnn_history.history['loss'], label='RNN Training Loss')
plt.plot(rnn_history.history['val_loss'], label='RNN Validation Loss')
plt.legend()
plt.title('RNN Loss')

plt.subplot(1, 2, 2)
plt.plot(lstm_history.history['loss'], label='LSTM Training Loss')
plt.plot(lstm_history.history['val_loss'], label='LSTM Validation Loss')
plt.legend()
plt.title('LSTM Loss')
plt.show()
