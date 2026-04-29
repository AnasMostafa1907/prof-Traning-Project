import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# 1. Setup & Load Data
os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:
    # Simplified pathing: looks for the file in a 'data' folder relative to script
    data_path = os.path.join("data", "fullDataSet_augmented.csv")
    dataset = pd.read_csv(data_path)
except FileNotFoundError:
    print("Error: 'fullDataSet_augmented.csv' not found.")
    exit()

# 2. Data Cleaning & Feature Engineering
dataset.columns = dataset.columns.str.strip()
dataset.rename(columns={'HOW HARD WAS THIS COURSE': 'HOW_HARD', 'FINAL GRADE': 'FINAL_GRADE'}, inplace=True)

# Convert to numeric and handle specific cleaning
numeric_cols = ['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD']
dataset[numeric_cols] = dataset[numeric_cols].apply(pd.to_numeric, errors='coerce')
dataset['ATTENDANCE'] = dataset['ATTENDANCE'].clip(upper=50) # Replaces cap_attendance function
dataset.dropna(subset=['FINAL_GRADE'], inplace=True)

# Feature Engineering
dataset['TOTAL_SCORE'] = dataset[['7TH', '12TH', 'COURSEWORK']].sum(axis=1)

# Define Features and Target
X = dataset[['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD', 'TOTAL_SCORE']].values
Y = dataset['FINAL_GRADE'].values

# 3. Preprocessing
X = SimpleImputer(strategy='mean').fit_transform(X)

le = LabelEncoder()
Y = le.fit_transform(Y)

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# 4. Modeling
models = {
    "Decision Tree": DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=0),
    "Neural Network": MLPClassifier(max_iter=1000, random_state=0),
    "Naive Bayes": GaussianNB()
}

print("\n--- Model Accuracies ---")
for name, model in models.items():
    model.fit(x_train, y_train)
    acc = accuracy_score(y_test, model.predict(x_test))
    print(f"{name}: {acc*100:.2f}%")

# 5. Prediction & Visualization
# Sample Prediction (using Neural Network)
sample = sc.transform([[10, 16, 14.5, 8.5, 2, 39]])
pred_grade = le.inverse_transform(models["Neural Network"].predict(sample))
print(f"\nSample Prediction: {pred_grade[0]}")

# Save Tree Plot
plt.figure(figsize=(15, 8))
plot_tree(models["Decision Tree"], filled=True, 
          feature_names=['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD', 'TOTAL_SCORE'], 
          class_names=le.classes_)
plt.savefig('tree_visualization.png')
print("✓ Saved 'tree_visualization.png'")