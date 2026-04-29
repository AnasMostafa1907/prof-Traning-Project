import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. SETUP & DATA GATHERING
print("="*30 + "\nGroup Members: Omar, Seif, Yusuf, Yassin, Abdelrahman\n" + "="*30)

try:
    df = pd.read_csv("originalData.csv")
    print(f"Data Loaded: {len(df)} rows")
except FileNotFoundError:
    print("Error: 'originalData.csv' not found."); exit()

# 2. DATA CLEANING
df.columns = df.columns.str.strip()
df.rename(columns={'HOW HARD WAS THIS COURSE': 'HOW_HARD', 'FINAL GRADE': 'FINAL_GRADE'}, inplace=True)

def normalize_grade(g):
    if pd.isna(g): return np.nan
    g = str(g).upper().strip().replace("'", "").replace("_", "")
    try:
        num = float(g)
        bins = [0, 41, 46, 51, 56, 61, 66, 71, 76, 81, 86, 91, 96, 101]
        labels = ["F", "D-", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]
        return pd.cut([num], bins=bins, labels=labels, right=False)[0]
    except ValueError:
        valid = ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "D-", "F"]
        return g if g in valid else np.nan

num_cols = ['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD']
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors='coerce')
df['ATTENDANCE'] = df['ATTENDANCE'].clip(upper=100)
df['FINAL_GRADE'] = df['FINAL_GRADE'].apply(normalize_grade)
df.dropna(subset=['FINAL_GRADE'], inplace=True)

# 3. FEATURE ENGINEERING & PREPROCESSING
df['TOTAL_SCORE'] = df[['7TH', '12TH', 'COURSEWORK']].sum(axis=1)
features = ['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD', 'TOTAL_SCORE']

X = SimpleImputer(strategy='mean').fit_transform(df[features])
le = LabelEncoder()
Y = le.fit_transform(df['FINAL_GRADE'])

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# 4. MODELING & SAVING
models = {
    "dt_model": DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=0),
    "mlp_model": MLPClassifier(max_iter=1000, random_state=0),
    "nb_model": GaussianNB(),
    "rf_model": RandomForestClassifier(n_estimators=100, criterion='entropy', random_state=0)
}

print("\n--- Model Accuracies ---")
for name, model in models.items():
    model.fit(x_train, y_train)
    acc = accuracy_score(y_test, model.predict(x_test))
    print(f"{name:10}: {acc*100:.2f}%")
    joblib.dump(model, f"{name}.pkl")

# Save Preprocessing Tools
joblib.dump(sc, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")
print("\nAll models and tools saved (.pkl)")

# 5. SAMPLE PREDICTION
sample = sc.transform([[10, 25, 18, 8, 2, 51]])
print("\n--- Sample Predictions ---")
for name, model in models.items():
    pred = le.inverse_transform(model.predict(sample))
    print(f"{name:10}: {pred[0]}")

# 6. VISUALIZATION
plt.figure(figsize=(15, 8))
plot_tree(models["dt_model"], filled=True, feature_names=features, class_names=le.classes_)
plt.title("Decision Tree Visualization")
plt.savefig('tree_visualization.png')
print("\n✓ Saved 'tree_visualization.png'")