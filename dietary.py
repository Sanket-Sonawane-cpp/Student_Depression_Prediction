import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("student_depression_dataset.csv")
'''diet = df["Dietary Habits"].value_counts()
diet.plot(kind="bar")
plt.title("Distribution of Dietary Habits")
plt.xlabel("Dietary Habits")
plt.ylabel("Count")
plt.show() ''' 
'''temp = df.iloc[3]
print(temp["Depression"])'''
for idx, row in df.iterrows():
    if row["Age"] > 50:
        print(f"{row}, Depression: {row['Depression']}")
'''diet = df["Dietary Habits"].value_counts()
diet.plot(kind="bar")
plt.title("Distribution of Dietary Habits")
plt.xlabel("Dietary Habits")
plt.ylabel("Count")
plt.show()'''