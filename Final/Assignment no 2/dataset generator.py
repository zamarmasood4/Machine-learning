import numpy as np
import pandas as pd

# Setting random seed for reproducibility
np.random.seed(42)

# Generate 500 data points for years of experience (random float numbers between 0 and 15 years)
years_experience = np.round(np.random.uniform(0, 15, 500), 1)

# Adjust Education Level to be more balanced
education_level = np.random.choice([1, 2, 3], size=500, p=[0.4, 0.3, 0.3])

# Salary adjustment based on education level
# Bachelor's (1) = base salary, Master's (2) = +10000, PhD (3) = +20000
education_adjustment = np.where(education_level == 1, 0, np.where(education_level == 2, 10000, 20000))

# Generate salaries with a slightly non-linear relationship for a more natural look
# Assuming salary increases by approximately $5000 per year of experience, with slight non-linearity
salaries = np.round(35000 + (years_experience * 5000) + education_adjustment + 
                   np.random.normal(0, 5000, 500) + (years_experience ** 0.5 * 1000), 2)

# Create the DataFrame
data_simulated = pd.DataFrame({
    'YearsExperience': years_experience,
    'EducationLevel': education_level,
    'Salary': salaries
})

# Replace numeric education levels with labels for better understanding
data_simulated['EducationLevel'] = data_simulated['EducationLevel'].replace({
    1: "Bachelor's", 2: "Master's", 3: "PhD"
})

# Save the refined DataFrame to an Excel file
data_simulated.to_excel('refined_multiple_linear_regression_data.xlsx', index=False)

print("Refined data saved to 'refined_multiple_linear_regression_data.xlsx'")
