import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
n_employees = 500
data = {
    'Age': np.random.randint(20, 60, size=n_employees),
    'YearsExperience': np.random.randint(0, 30, size=n_employees),
    'Salary': np.random.randint(40000, 150000, size=n_employees),
    'Satisfaction': np.random.randint(1, 11, size=n_employees), # 1-10 scale
    'WorkLifeBalance': np.random.randint(1, 11, size=n_employees), # 1-10 scale
    'Promotions': np.random.randint(0, 5, size=n_employees),
    'Left': np.random.choice([0, 1], size=n_employees, p=[0.7, 0.3]) # 0: stayed, 1: left
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Preparation ---
# Handle missing values (synthetic data, so no missing values in this example)
# ... (Add code here to handle missing values if needed in real data) ...
# Feature Engineering (example: create a composite score)
df['OverallScore'] = df['Satisfaction'] + df['WorkLifeBalance']
# One-hot encoding for categorical features (if any)
# ... (Add code here if needed) ...
# --- 3. Data Splitting ---
X = df[['Age', 'YearsExperience', 'Salary', 'OverallScore', 'Promotions']]
y = df['Left']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# --- 4. Model Training ---
model = LogisticRegression()
model.fit(X_train, y_train)
# --- 5. Model Evaluation ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy}")
# --- 6. Visualization ---
plt.figure(figsize=(8, 6))
sns.countplot(x='Left', data=df)
plt.title('Employee Turnover')
plt.xlabel('Left (0: Stayed, 1: Left)')
plt.ylabel('Count')
plt.savefig('employee_turnover.png')
print("Plot saved to employee_turnover.png")
plt.figure(figsize=(8,6))
sns.heatmap(df[['Age', 'YearsExperience', 'Salary', 'Satisfaction', 'WorkLifeBalance', 'Promotions', 'Left']].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.savefig('correlation_matrix.png')
print("Plot saved to correlation_matrix.png")