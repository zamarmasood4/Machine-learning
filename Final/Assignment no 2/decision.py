import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

file_path = 'decision tree.xlsx'
df = pd.read_excel(file_path)

df_encoded = pd.get_dummies(df.drop('Buys_Computer', axis=1))
target = df['Buys_Computer'].apply(lambda x: 1 if x == 'Yes' else 0)

clf = DecisionTreeClassifier(criterion='gini', random_state=0)
clf.fit(df_encoded, target)

plt.figure(figsize=(12, 8))
plot_tree(clf, feature_names=df_encoded.columns, class_names=['No', 'Yes'], filled=True, rounded=True)
plt.title("Decision Tree for Buying Computer Prediction")
plt.show()
