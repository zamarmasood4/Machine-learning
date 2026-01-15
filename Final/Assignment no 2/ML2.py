import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

file_path = 'multiple_linear_regression_data.xlsx' 
data = pd.read_excel(file_path)

data = pd.get_dummies(data, columns=['EducationLevel'], drop_first=True)

data['EducationLevel_Numeric'] = data['EducationLevel_Master\'s'] * 1 + data['EducationLevel_PhD'] * 2

X = data[['YearsExperience', 'EducationLevel_Master\'s', 'EducationLevel_PhD']]  # Independent variables
y = data['Salary']  

plt.figure(1)
plt.scatter(data['YearsExperience'], y, color='blue', label='Years of Experience vs Salary')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Scatter Plot of Years of Experience vs Salary')
plt.legend()
plt.show()

plt.figure(2)
plt.scatter(data['EducationLevel_Numeric'], y, color='purple', label='Education Level vs Salary')
plt.xlabel('Education Level (Numeric)')
plt.ylabel('Salary')
plt.title('Scatter Plot of Education Level vs Salary')
plt.legend()
plt.show()

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(data['YearsExperience'], data['EducationLevel_Numeric'], y, c='blue', label='Data Points')

ax.set_xlabel('Years of Experience')
ax.set_ylabel('Education Level')
ax.set_zlabel('Salary')
ax.set_title('3D Scatter Plot combining Experience, Education Level, and Salary')

years_experience = float(input("Enter years of experience: "))
education_level = input("Enter education level (Bachelor's/Master's/PhD): ")

education_encoded = [0, 0]  
if education_level == "Master's":
    education_encoded = [1, 0]
elif education_level == "PhD":
    education_encoded = [0, 1]

input_data = [[years_experience] + education_encoded]
regressor = LinearRegression()
regressor.fit(X, y)
predicted_salary = regressor.predict(input_data)

ax.scatter(years_experience, education_encoded[0] + education_encoded[1] * 2, predicted_salary, c='yellow', edgecolor='black', s=200, zorder=10, label=f'Input: {years_experience} years experience, {education_level}')

ax.set_xlabel('Years of Experience')
ax.set_ylabel('Education Level')
ax.set_zlabel('Salary')
ax.set_title('3D Scatter Plot combining Experience, Education Level, and Salary with User Input')
ax.legend()

plt.show()

