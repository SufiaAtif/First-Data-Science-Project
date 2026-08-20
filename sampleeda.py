#-------------------------------------------------------------
# 📌 IMPORT LIBRARIES FOR EDA
#-------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#-------------------------------------------------------------
# 📌 LOAD DATA
#-------------------------------------------------------------
df = pd.read_csv("Student Depression Dataset.csv")

#-------------------------------------------------------------
# 📌 FEATURE ENGINEERING EXAMPLES (optional)
#-------------------------------------------------------------
df['Stress_Score'] = df['Academic Pressure'] + df['Work Pressure'] + df['Financial Stress']
df['Satisfaction_Score'] = df['Study Satisfaction'] + df['Job Satisfaction']

#-------------------------------------------------------------
# 📌 SUMMARY STATISTICS
#-------------------------------------------------------------
print("\n===== SUMMARY STATISTICS =====")
print(df.describe(include='all'))

# Mean, Median, Mode
print("\n===== MEAN, MEDIAN, MODE =====")
for col in df.select_dtypes(include=[np.number]).columns:
    print(f"{col}: mean={df[col].mean():.2f}, median={df[col].median():.2f}, mode={df[col].mode()[0]}")

#-------------------------------------------------------------
# 📌 DATA TYPES & UNIQUE VALUES
#-------------------------------------------------------------
print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== UNIQUE VALUE COUNTS =====")
for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")

#-------------------------------------------------------------
# 📌 MISSING VALUE ANALYSIS
#-------------------------------------------------------------
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

plt.figure(figsize=(10,5))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values Heatmap")
plt.show()

#-------------------------------------------------------------
# 📌 OUTLIER DETECTION USING IQR
#-------------------------------------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns
Q1 = df[numeric_cols].quantile(0.25)
Q3 = df[numeric_cols].quantile(0.75)
IQR = Q3 - Q1
outliers = ((df[numeric_cols] < (Q1 - 1.5 * IQR)) |
            (df[numeric_cols] > (Q3 + 1.5 * IQR))).sum()

print("\n===== OUTLIERS PER COLUMN =====")
print(outliers)

# Boxplots
for col in numeric_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()

#-------------------------------------------------------------
# 📌 FEATURE DISTRIBUTION ANALYSIS (Histograms)
#-------------------------------------------------------------
for col in numeric_cols:
    plt.figure(figsize=(6,4))
    plt.hist(df[col].dropna(), bins=30, color='skyblue', edgecolor='black')
    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()

#-------------------------------------------------------------
# 📌 CORRELATION ANALYSIS
#-------------------------------------------------------------
plt.figure(figsize=(12,8))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

#-------------------------------------------------------------
# 📌 PAIRWISE FEATURE RELATIONSHIPS (Scatter Matrix / Pairplot)
#-------------------------------------------------------------
sample_size = min(500, len(df))
sns.pairplot(df[numeric_cols].sample(sample_size))
plt.show()

#-------------------------------------------------------------
# 📌 GROUPED AGGREGATIONS (example)
#-------------------------------------------------------------
if "Gender" in df.columns:
    print("\n===== MEAN VALUES GROUPED BY GENDER =====")
    print(df.groupby("Gender")[numeric_cols].mean())

if "City" in df.columns:
    print("\n===== COUNT PER CITY =====")
    print(df["City"].value_counts().head(20))

#-------------------------------------------------------------
# 📌 TREND ANALYSIS (if time-related columns exist)
#-------------------------------------------------------------
if "Year" in df.columns or "Date" in df.columns:
    # Example: converting to datetime if "Date" exists
    if "Date" in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df.groupby(df['Date'].dt.year)['Depression'].mean().plot()
        plt.title("Depression Trend by Year")
        plt.show()
    elif "Year" in df.columns:
        df.groupby("Year")['Depression'].mean().plot()
        plt.title("Depression Trend by Year")
        plt.show()

print("\n===== EDA COMPLETED SUCCESSFULLY =====")
