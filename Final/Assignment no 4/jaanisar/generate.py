import pandas as pd
import numpy as np
from sklearn.utils import resample

# Original data dictionary
data = {
    "Pclass": [3, 1, 3, 3, 1, 1, 3, 2, 3, 3],
    "Sex": [1, 1, 1, 1, 0, 1, 0, 0, 1, 0],
    "Age": [17, 60, 64, 35, 70, 30, 71, 74, 63, 28],
    "Fare": [22.836, 21.854, 417.532, 143.805, 263.859, 156.376, 470.933, 137.055, 220.532, 437.638],
    "Embarked": [0, 0, 2, 1, 2, 1, 0, 2, 2, 2],
    "FamilySize": [7, 8, 8, 7, 5, 1, 9, 7, 2, 6],
    "Survived": [0, 1, 0, 1, 0, 1, 0, 0, 1, 1],
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Separate majority and minority classes
df_majority = df[df["Survived"] == 0]
df_minority = df[df["Survived"] == 1]

# Oversample minority class
df_minority_upsampled = resample(
    df_minority,
    replace=True,  # Sample with replacement
    n_samples=480,  # Slightly reduce the oversample size
    random_state=42,
)

# Oversample majority class
df_majority_upsampled = resample(
    df_majority,
    replace=True,  # Sample with replacement
    n_samples=520,  # Slightly reduce the oversample size
    random_state=42,
)

# Combine and add perturbations
df_balanced = pd.concat([df_majority_upsampled, df_minority_upsampled]).reset_index(drop=True)

# Add slight random perturbations to generate synthetic data
def add_noise(row):
    row["Age"] = max(0, row["Age"] + np.random.normal(0, 7))  # More variability for age
    row["Fare"] = max(0, row["Fare"] + np.random.normal(0, 70))  # Increased noise for fare
    row["FamilySize"] = max(1, row["FamilySize"] + np.random.randint(-2, 3))  # Allow bigger FamilySize variation
    row["Pclass"] = max(1, min(3, row["Pclass"] + np.random.choice([-1, 0, 1], p=[0.2, 0.6, 0.2])))  # Small changes in Pclass
    row["Embarked"] = max(0, min(2, row["Embarked"] + np.random.choice([-1, 0, 1], p=[0.3, 0.4, 0.3])))  # Perturb Embarked
    return row

df_balanced = df_balanced.apply(add_noise, axis=1)

# Shuffle the dataset
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Introduce slight label noise
def add_label_noise(label, noise_prob=0.05):
    if np.random.rand() < noise_prob:
        return 1 - label  # Flip the label
    return label

df_balanced["Survived"] = df_balanced["Survived"].apply(add_label_noise)

# Save to CSV
csv_file_path = "synthetic_balanced_data.csv"
df_balanced.to_csv(csv_file_path, index=False)

print(f"Synthetic balanced dataset saved to {csv_file_path}")
