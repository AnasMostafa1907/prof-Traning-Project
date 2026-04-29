import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Data
try:
    df = pd.read_csv('dataset.txt')
except FileNotFoundError:
    print("Error: 'dataset.txt' not found.")
    exit()

# 2. Global Settings
sns.set_theme(style="whitegrid")
grade_order = ['A+', 'A', 'A-', 'B+', 'B', 'B-', 'C+', 'C', 'C-', 'D+', 'D', 'F']

# --- Graph 1: Bar Chart ---
plt.figure(figsize=(10, 6))
sns.countplot(x='FINAL_GRADE', data=df, order=grade_order, palette='viridis')
plt.title('Distribution of Final Grades')
plt.savefig('1_grade_bar_chart.png')

# --- Graph 2: Boxplot ---
plt.figure(figsize=(12, 6))
sns.boxplot(x='FINAL_GRADE', y='MIDTERM_7TH', data=df, order=grade_order, palette='coolwarm')
plt.title('Range of 7th Week Scores per Final Grade')
plt.ylabel('7th Week Midterm Score (Max 30)')
plt.ylim(0, 31)
plt.savefig('2_midterm_boxplot.png')

# --- Graph 3: Scatter Plot ---
plt.figure(figsize=(8, 6))
sns.scatterplot(x='MIDTERM_7TH', y='EXAM_12TH', hue='FINAL_GRADE', hue_order=grade_order, data=df, palette='Spectral')
plt.title('Correlation: 7th Week vs 12th Week Exams')
plt.xlabel('7th Week Score (0-30)')
plt.ylabel('12th Week Score (0-20)')
plt.xlim(0, 31)
plt.ylim(0, 21)
plt.savefig('3_exam_correlation.png')

# --- Graph 4: Difficulty ---
plt.figure(figsize=(7, 5))
sns.countplot(x='DIFFICULTY', data=df, palette='magma')
plt.title('Student Perception of Difficulty (0-5)')
plt.savefig('4_difficulty.png')

# --- Graph 5: Pie Chart ---
plt.figure(figsize=(8, 8))
df['Grade_Group'] = df['FINAL_GRADE'].astype(str).str[0] 
counts = df['Grade_Group'].value_counts()
plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'), explode=[0.05]*len(counts))
plt.title('Percentage of Students by Grade Group')
plt.savefig('5_grade_pie_chart.png')

plt.show()
print("All graphs generated and saved.")