import numpy as np
import pandas as pd

# Seed for reproducibility
np.random.seed(42)

# Number of data points
num_points = 1000  # Updated to generate 1000 data points

# Generate random years of experience (between 0 and 30 years)
years_experience = np.random.uniform(0, 30, num_points)

# Define a simple linear relationship (Salary = 2500 * YearsExperience + 30000) + noise
true_coeff = 2500
base_salary = 30000
noise = np.random.normal(0, 5000, num_points)  # Adding some noise for realism

# Calculate salaries with approximately 70% accuracy
salaries = true_coeff * years_experience + base_salary + noise

# Create a DataFrame to store the dataset
dataset = pd.DataFrame({
    'YearsExperience': years_experience,
    'Salary': salaries
})

# Display the first few rows of the dataset
print(dataset.head())

# Save the dataset to a CSV file
dataset.to_csv('salarydata.csv', index=False)
