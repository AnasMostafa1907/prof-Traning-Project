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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. SETUP
os.chdir(os.path.dirname(os.path.abspath(__file__)))
print("="*30 + "\nGroup Members:\n1-Omar Aboelela\n2-Seif Osama\n3-Yusuf Ayman\n4-Yassin Waleed\n5-Abdelrahman Saber\n" + "="*30)

# 2. DATA GATHERING
try:
    # Simplified pathing - assumes 'data' folder is in the parent directory
    data_path = os.path.join("..", "data", "fullDataSet_preprocessed.csv")
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {len(df)} rows")
except FileNotFoundError:
    print("Error: Dataset file not found.")
    exit()

# 3. DATA CLEANING
df.columns = df.columns.str.strip()
df.rename(columns={'HOW HARD WAS THIS COURSE': 'HOW_HARD', 'FINAL GRADE': 'FINAL_GRADE'}, inplace=True)

def normalize_grade(g):
    if pd.isna(g): return np.nan
    g = str(g).upper().strip().replace("'", "").replace("_", "")
    
    # Handle Numeric strings
    try:
        num = float(g)
        bins = [0, 41, 46, 51, 56, 61, 66, 71, 76, 81, 86, 91, 96, 101]
        labels = ["F", "D-", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]
        return pd.cut([num], bins=bins, labels=labels, right=False)[0]
    except ValueError:
        valid_grades = ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "D-", "F"]
        return g if g in valid_grades else np.nan

# Clean Numeric Columns
num_cols = ['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD']
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors='coerce')
df['ATTENDANCE'] = df['ATTENDANCE'].clip(upper=50)

# Normalize and drop invalid grades
df['FINAL_GRADE'] = df['FINAL_GRADE'].apply(normalize_grade)
df.dropna(subset=['FINAL_GRADE'], inplace=True)

# 4. FEATURE ENGINEERING
df['TOTAL_SCORE'] = df[['7TH', '12TH', 'COURSEWORK']].sum(axis=1)
features = ['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD', 'TOTAL_SCORE']
X = df[features].values
Y = df['FINAL_GRADE'].values

# 5. PREPROCESSING
X = SimpleImputer(strategy='mean').fit_transform(X)
le = LabelEncoder()
Y = le.fit_transform(Y)

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# 6. MODELING
models = {
    "Decision Tree": DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=0),
    "Neural Network": MLPClassifier(max_iter=1000, random_state=0),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=200, criterion='entropy', random_state=0)
}

print("\n--- Model Accuracies ---")
for name, model in models.items():
    model.fit(x_train, y_train)
    acc = accuracy_score(y_test, model.predict(x_test))
    print(f"{name:15}: {acc*100:.2f}%")

# 7. DEPLOYMENT
sample_student = sc.transform([[10, 25, 18, 8, 2, 51]])
print("\n--- Sample Prediction ---")
for name, model in models.items():
    pred = le.inverse_transform(model.predict(sample_student))
    print(f"{name:15}: {pred[0]}")

# 8. VISUALIZATION
plt.figure(figsize=(15, 8))
plot_tree(models["Decision Tree"], filled=True, feature_names=features, class_names=le.classes_)
plt.title("Decision Tree Visualization")
plt.savefig('tree_visualization.png')
print("\n✓ Saved 'tree_visualization.png'")