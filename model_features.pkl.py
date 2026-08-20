#-------------------------------------------------------------
# 📌 CREATE model_features.pkl FOR STREAMLIT APP
#-------------------------------------------------------------

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

#-------------------------------------------------------------
# 📌 LOAD DATA
#-------------------------------------------------------------
df = pd.read_csv("Student Depression Dataset.csv")

#-------------------------------------------------------------
# 📌 FEATURE ENGINEERING (must match training!)
#-------------------------------------------------------------
df['Stress_Score'] = df['Academic Pressure'] + df['Work Pressure'] + df['Financial Stress']
df['Satisfaction_Score'] = df['Study Satisfaction'] + df['Job Satisfaction']

#-------------------------------------------------------------
# 📌 FIX MISSING VALUES
#-------------------------------------------------------------
df['Financial Stress'] = df['Financial Stress'].fillna(df['Financial Stress'].median())

#-------------------------------------------------------------
# 📌 REMOVE INVALID CITY ENTRIES
#-------------------------------------------------------------
invalid_cities = [
    "3.0", "M.Tech", "Less Delhi", "City", "ME",
    "Bhavna", "Saanvi", "Mira", "Vaanya", "Gaurav",
    "Harsh", "Reyansh", "Kibara", "Rashi",
    "M.Com", "Nalyan", "Mihir", "Nalini", "Nandini", "Khaziabad"
]

if "City" in df.columns:
    df = df[~df['City'].isin(invalid_cities)]

#-------------------------------------------------------------
# 📌 FIX DATA TYPES
#-------------------------------------------------------------
df['Age'] = df['Age'].astype(int)
df['Depression'] = df['Depression'].astype(int)

#-------------------------------------------------------------
# 📌 LABEL ENCODE BINARY COLUMNS
#-------------------------------------------------------------
binary_cols = [
    'Gender',
    'Have you ever had suicidal thoughts ?',
    'Family History of Mental Illness'
]

encoders = {}

for col in binary_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

#-------------------------------------------------------------
# 📌 ONE-HOT ENCODE CATEGORICAL COLUMNS
#-------------------------------------------------------------
one_hot_cols = ['Sleep Duration', 'Dietary Habits', 'Degree', 'City', 'Profession']
one_hot_cols = [c for c in one_hot_cols if c in df.columns]

df = pd.get_dummies(df, columns=one_hot_cols, drop_first=False)

#-------------------------------------------------------------
# 📌 CREATE FEATURE LIST
#-------------------------------------------------------------
X = df.drop("Depression", axis=1)
model_features = X.columns.tolist()

#-------------------------------------------------------------
# 📌 SAVE model_features.pkl
#-------------------------------------------------------------
joblib.dump(model_features, "model_features.pkl")

print("model_features.pkl created successfully!")
print("Total features:", len(model_features))
print("First 20 features:", model_features[:20])
