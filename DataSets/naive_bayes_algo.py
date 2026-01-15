import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the dataset from the CSV file
df = pd.read_csv('C:/Users/FLH/Desktop/ML Task 2/classification.csv')

# Define features and target variable
X = df[['glucose', 'bloodpressure']]
y = df['diabetes']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the Gaussian Naive Bayes classifier
gnb = GaussianNB()

# Fit the model on the training data
gnb.fit(X_train, y_train)

# Make predictions on the test data
y_pred = gnb.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy * 100:.2f}')
print('Confusion Matrix:\n', conf_matrix)
print('Classification Report:\n', class_report)

# Ask user for input
glucose = float(input("Enter glucose level: "))
bloodpressure = float(input("Enter blood pressure level: "))

# Create a DataFrame for the input
user_input = pd.DataFrame([[glucose, bloodpressure]], columns=['glucose', 'bloodpressure'])

# Predict diabetes for the user input
prediction = gnb.predict(user_input)

# Output the prediction
if prediction[0] == 1:
    print("Diabetes Prediction: Yes")
else:
    print("Diabetes Prediction: No")
