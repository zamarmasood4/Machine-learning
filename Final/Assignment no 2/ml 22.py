import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Load the dataset from the CSV file
df = pd.read_excel('student_drug_addiction_data.xlsx')

# Encode categorical features using LabelEncoder
label_encoder_stress = LabelEncoder()
label_encoder_parental = LabelEncoder()
label_encoder_extracurricular = LabelEncoder()

# Fit the encoders on the entire dataset
df['Stress Level'] = label_encoder_stress.fit_transform(df['Stress Level'])
df['Parental Supervision'] = label_encoder_parental.fit_transform(df['Parental Supervision'])
df['Extracurricular Activities'] = label_encoder_extracurricular.fit_transform(df['Extracurricular Activities'])
df['Addicted'] = label_encoder_extracurricular.fit_transform(df['Addicted'])

# Define features and target variable
X = df[['GPA', 'Stress Level', 'Parental Supervision', 'Extracurricular Activities']]
y = df['Addicted']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=12)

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
gpa = float(input("Enter GPA: "))
stress_level = input("Enter Stress Level (Low, Moderate, High): ")
parental_supervision = input("Parental Supervision (Yes, No): ")
extracurricular_activities = input("Extracurricular Activities (Yes, No): ")

# Convert user input to numeric values using the same LabelEncoders
stress_level_encoded = label_encoder_stress.transform([stress_level])[0]
parental_supervision_encoded = label_encoder_parental.transform([parental_supervision])[0]
extracurricular_activities_encoded = label_encoder_extracurricular.transform([extracurricular_activities])[0]

# Create a DataFrame for the user input
user_input = pd.DataFrame([[gpa, stress_level_encoded, parental_supervision_encoded, extracurricular_activities_encoded]], 
                          columns=['GPA', 'Stress Level', 'Parental Supervision', 'Extracurricular Activities'])

# Predict addiction for the user input
prediction = gnb.predict(user_input)

# Output the prediction
if prediction[0] == 1:
    print("Addiction Prediction: Yes")
else:
    print("Addiction Prediction: No")
