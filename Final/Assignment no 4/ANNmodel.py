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
data = pd.read_csv("synthetic_student_data.csv")

# Split into features (X) and target (y)
X = data.drop(columns=['Addicted'])
y = data['Addicted']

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

# Apply early stopping to avoid overfitting
early_stopping = EarlyStopping(
    monitor='val_loss', 
    patience=10,  # Number of epochs with no improvement after which training will stop
    restore_best_weights=True
)

# Apply learning rate reduction on plateau
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.5,  # Reduce learning rate by half
    patience=5,  # Number of epochs with no improvement before reducing the learning rate
    min_lr=0.00001  # Minimum learning rate
)

# Train the ANN model
model = build_ann(input_dim=X_train.shape[1])
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    verbose=1,
    callbacks=[early_stopping, reduce_lr]  # Add callbacks for early stopping and learning rate reduction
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
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Addicted', 'Not Addicted'], yticklabels=['Addicted', 'Not Addicted'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.show()

plot_confusion_matrix(cm)

# Retrain the model with fine-tuning (if desired after initial training)
history_finetuned = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,  # You can reduce or increase epochs based on your preference
    batch_size=32,
    verbose=1,
    callbacks=[early_stopping, reduce_lr]  # Add callbacks for early stopping and learning rate reduction
)

# Make predictions on the test set for fine-tuned model
y_pred_proba_finetuned = model.predict(X_test).ravel()
y_pred_finetuned = (y_pred_proba_finetuned > 0.5).astype(int)

# Evaluate the fine-tuned model
print("\nConfusion Matrix (Fine-Tuned Model):")
cm_finetuned = confusion_matrix(y_test, y_pred_finetuned)
print(cm_finetuned)

print("\nClassification Report (Fine-Tuned Model):")
print(classification_report(y_test, y_pred_finetuned))

print("\nROC-AUC Score (Fine-Tuned Model):", roc_auc_score(y_test, y_pred_proba_finetuned))
print("\nAccuracy Score (Fine-Tuned Model):", accuracy_score(y_test, y_pred_finetuned))

# Plot fine-tuned training history
plot_history(history_finetuned)

# Heatmap for Fine-Tuned Confusion Matrix
plot_confusion_matrix(cm_finetuned)

# Predict new data
def predict_new_data(new_data):
    """
    Predict addiction status for new data.

    Args:
        new_data (list or array-like): New data points with same number of features as training data.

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
    
    print(f"\nPrediction: {'Addicted' if predictions[0] == 1 else 'Not Addicted'}")
    print(f"Probability of Addiction: {predictions_proba[0]:.2f}")

# Call the interactive prediction
interactive_prediction()
