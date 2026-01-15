import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Load the modified dataset
data = pd.read_csv('C:/Users/FLH/Desktop/ML Task 2/modified_dataset.csv')

# Scatter plot of study_hours vs GPA
plt.scatter(data['study_hours'], data['gpa'], color='blue')
plt.title('Study Hours vs GPA')
plt.xlabel('Study Hours')
plt.ylabel('GPA')
plt.show()

# Preparing the data for multilinear regression
X = data[['study_hours', 'class_attendance']]  # Independent variables
y = data['gpa']  # Dependent variable

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predicting on the test set
y_pred = model.predict(X_test)

# Evaluating the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")

# Scatter plot of class_attendance vs GPA
plt.scatter(data['class_attendance'], data['gpa'], color='green')
plt.title('Class Attendance vs GPA')
plt.xlabel('Class Attendance (%)')
plt.ylabel('GPA')
plt.show()

# Predict GPA based on user input for both study hours and class attendance
study_hours_input = float(input("Enter the number of study hours: "))
class_attendance_input = float(input("Enter the class attendance percentage: "))

# Convert user inputs into a pandas DataFrame with the correct feature names
user_input_df = pd.DataFrame({
    'study_hours': [study_hours_input], 
    'class_attendance': [class_attendance_input]
})

# Predict the GPA using the model
predicted_gpa = model.predict(user_input_df)
print(f"The predicted GPA is: {predicted_gpa[0]:.2f}")

# Scatter plot of study_hours vs GPA with user input point
plt.scatter(data['study_hours'], data['gpa'], color='blue', label='Data Points')
plt.scatter(study_hours_input, predicted_gpa, color='yellow', edgecolor='black', s=100, zorder=5, label='User Input')
plt.title('Study Hours vs GPA with User Input')
plt.xlabel('Study Hours')
plt.ylabel('GPA')
plt.legend()
plt.show()

# Scatter plot of class_attendance vs GPA with user input point
plt.scatter(data['class_attendance'], data['gpa'], color='green', label='Data Points')
plt.scatter(class_attendance_input, predicted_gpa, color='yellow', edgecolor='black', s=100, zorder=5, label='User Input')
plt.title('Class Attendance vs GPA with User Input')
plt.xlabel('Class Attendance (%)')
plt.ylabel('GPA')
plt.legend()
plt.show()
