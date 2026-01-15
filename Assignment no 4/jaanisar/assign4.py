import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns

# Load the synthetic dataset
data = pd.read_csv("synthetic_balanced_data.csv")  # Update the filename if needed

# Split into features (X) and target (y)
X = data.drop(columns=['Survived'])  # Features
y = data['Survived']  # Target variable

# Preprocess the features: scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Build the ANN model
def build_ann(input_dim):
    model = Sequential([
        Dense(64, input_dim=input_dim, activation='relu'),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')  # Output layer for binary classification
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss', 
    patience=10,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.5, 
    patience=5, 
    min_lr=0.00001
)

# Train the ANN model
model = build_ann(input_dim=X_train.shape[1])
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    verbose=1,
    callbacks=[early_stopping, reduce_lr]
)

# Make predictions on the test set
y_pred_proba = model.predict(X_test).ravel()
y_pred = (y_pred_proba > 0.5).astype(int)

# Evaluate the model
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nROC-AUC Score:", roc_auc_score(y_test, y_pred_proba))
print("\nAccuracy Score:", accuracy_score(y_test, y_pred))

# Plot training history
def plot_history(history):
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()

plot_history(history)

# Heatmap for Confusion Matrix
def plot_confusion_matrix(cm):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Survived', 'Survived'], yticklabels=['Not Survived', 'Survived'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.show()

plot_confusion_matrix(cm)

# Predict new data
def predict_new_data(new_data):
    """
    Predict survival status for new data.

    Args:
        new_data (list or array-like): New data points with the same number of features as training data.

    Returns:
        list: Predictions (0 or 1) for each data point.
    """
    new_data_scaled = scaler.transform(new_data)  # Scale new data using the same scaler
    predictions_proba = model.predict(new_data_scaled).ravel()
    predictions = (predictions_proba > 0.5).astype(int)
    return predictions, predictions_proba

# Interactive Input
def interactive_prediction():
    print("\nEnter new data for prediction (separated by commas):")
    input_str = input("Input values: ")
    input_values = list(map(float, input_str.split(',')))
    
    if len(input_values) != X.shape[1]:
        print(f"Error: Expected {X.shape[1]} features, but got {len(input_values)}.")
        return
    
    new_data = [input_values]
    predictions, predictions_proba = predict_new_data(new_data)
    
    print(f"\nPrediction: {'Survived' if predictions[0] == 1 else 'Not Survived'}")
    print(f"Probability of Survival: {predictions_proba[0]:.2f}")

# Call the interactive prediction
interactive_prediction()
