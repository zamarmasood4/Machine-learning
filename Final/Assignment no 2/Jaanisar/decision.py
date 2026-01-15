import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

file_path = 'haha.xlsx' 
df = pd.read_excel(file_path)

df_encoded = pd.get_dummies(df.drop('Decision', axis=1))
target = df['Decision']

clf = DecisionTreeClassifier(criterion='gini', random_state=0)
clf.fit(df_encoded, target)

plt.figure(figsize=(12, 8))  
plot_tree(clf, feature_names=df_encoded.columns, class_names=clf.classes_, 
          filled=True, rounded=True, proportion=True)  
plt.title("Decision Tree for Activity Decision Based on Weather, Parents, and Money")
plt.show()
