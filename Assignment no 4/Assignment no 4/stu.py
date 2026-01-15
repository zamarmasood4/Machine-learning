import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Set a seed for reproducibility
np.random.seed(42)

# Define the dataset parameters
n_samples_per_class = 500  # Number of samples per class
classes = [0, 1]           # Binary classes
categories = ['Low', 'Moderate', 'High']  # Example categorical levels

# Generate synthetic data
def generate_data(n_samples, classes, categories):
    # Numerical feature: GPA (normally distributed with different means for each class)
    gpa_class0 = np.random.normal(loc=3.0, scale=0.3, size=n_samples)
    gpa_class1 = np.random.normal(loc=2.5, scale=0.3, size=n_samples)

    # Categorical feature: Stress Level
    stress_class0 = np.random.choice(categories, size=n_samples, p=[0.5, 0.4, 0.1])
    stress_class1 = np.random.choice(categories, size=n_samples, p=[0.2, 0.3, 0.5])

    # Binary feature: Parental Supervision
    parental_supervision_class0 = np.random.choice(['Yes', 'No'], size=n_samples, p=[0.7, 0.3])
    parental_supervision_class1 = np.random.choice(['Yes', 'No'], size=n_samples, p=[0.3, 0.7])

    # Binary feature: Extracurricular Activities
    extracurricular_class0 = np.random.choice(['Yes', 'No'], size=n_samples, p=[0.6, 0.4])
    extracurricular_class1 = np.random.choice(['Yes', 'No'], size=n_samples, p=[0.4, 0.6])

    # Combine features into a DataFrame
    class0 = pd.DataFrame({
        'GPA': gpa_class0,
        'Stress Level': stress_class0,
        'Parental Supervision': parental_supervision_class0,
        'Extracurricular Activities': extracurricular_class0,
        'Addicted': 0  # Label for class 0
    })
    class1 = pd.DataFrame({
        'GPA': gpa_class1,
        'Stress Level': stress_class1,
        'Parental Supervision': parental_supervision_class1,
        'Extracurricular Activities': extracurricular_class1,
        'Addicted': 1  # Label for class 1
    })

    # Combine class 0 and class 1 datasets
    data = pd.concat([class0, class1], ignore_index=True)
    return data

# Generate a balanced dataset
data = generate_data(n_samples_per_class, classes, categories)

# Preprocess categorical features using LabelEncoder
le = LabelEncoder()
for col in ['Stress Level', 'Parental Supervision', 'Extracurricular Activities']:
    data[col] = le.fit_transform(data[col])

# Split into features (X) and target (y)
X = data.drop(columns=['Addicted'])
y = data['Addicted']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a Naive Bayes classifier
model = GaussianNB()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the dataset to a file for inspection
data.to_csv("synthetic_student_data.csv", index=False)
print("\nSynthetic dataset saved as 'synthetic_student_data.csv'")
