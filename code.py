# ==========================================
# EUROPEAN BANK CUSTOMER CHURN ANALYSIS
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Display settings
pd.set_option('display.max_columns', None)
sns.set_style("whitegrid")

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("European_Bank.csv")

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Info")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

# ==========================================
# DATA CLEANING
# ==========================================

df.drop_duplicates(inplace=True)

print("\nAfter Removing Duplicates:")
print(df.shape)

# ==========================================
# DESCRIPTIVE STATISTICS
# ==========================================

print("\nStatistical Summary")
print(df.describe())

# ==========================================
# OVERALL CHURN RATE
# ==========================================

churn_rate = (df['Exited'].sum() / len(df)) * 100

print("\nOverall Churn Rate:")
print(round(churn_rate, 2), "%")

# ==========================================
# CHURN DISTRIBUTION
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x='Exited', data=df)
plt.title('Customer Churn Distribution')
plt.xlabel('Exited')
plt.ylabel('Count')
plt.show()

# ==========================================
# GEOGRAPHY ANALYSIS
# ==========================================

print("\nChurn by Geography")
print(pd.crosstab(df['Geography'], df['Exited']))

plt.figure(figsize=(8,5))
sns.countplot(x='Geography', hue='Exited', data=df)
plt.title('Churn by Geography')
plt.show()

# ==========================================
# GENDER ANALYSIS
# ==========================================

print("\nChurn by Gender")
print(pd.crosstab(df['Gender'], df['Exited']))

plt.figure(figsize=(6,4))
sns.countplot(x='Gender', hue='Exited', data=df)
plt.title('Churn by Gender')
plt.show()

# ==========================================
# AGE ANALYSIS
# ==========================================

plt.figure(figsize=(8,5))
sns.histplot(data=df, x='Age', hue='Exited',
             bins=30, kde=True)
plt.title('Age Distribution by Churn')
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x='Exited', y='Age', data=df)
plt.title('Age vs Churn')
plt.show()

# ==========================================
# CREDIT SCORE ANALYSIS
# ==========================================

plt.figure(figsize=(8,5))
sns.boxplot(x='Exited', y='CreditScore', data=df)
plt.title('Credit Score vs Churn')
plt.show()

# ==========================================
# BALANCE ANALYSIS
# ==========================================

plt.figure(figsize=(8,5))
sns.boxplot(x='Exited', y='Balance', data=df)
plt.title('Balance vs Churn')
plt.show()

# ==========================================
# SALARY ANALYSIS
# ==========================================

plt.figure(figsize=(8,5))
sns.boxplot(x='Exited', y='EstimatedSalary', data=df)
plt.title('Salary vs Churn')
plt.show()

# ==========================================
# TENURE ANALYSIS
# ==========================================

print("\nAverage Tenure")
print(df.groupby('Exited')['Tenure'].mean())

plt.figure(figsize=(8,5))
sns.boxplot(x='Exited', y='Tenure', data=df)
plt.title('Tenure vs Churn')
plt.show()

# ==========================================
# ACTIVE MEMBER ANALYSIS
# ==========================================

print("\nActive Membership Analysis")
print(pd.crosstab(df['IsActiveMember'], df['Exited']))

plt.figure(figsize=(6,4))
sns.countplot(x='IsActiveMember',
              hue='Exited',
              data=df)
plt.title('Active Membership vs Churn')
plt.show()

# ==========================================
# CREDIT CARD ANALYSIS
# ==========================================

print("\nCredit Card Analysis")
print(pd.crosstab(df['HasCrCard'], df['Exited']))

plt.figure(figsize=(6,4))
sns.countplot(x='HasCrCard',
              hue='Exited',
              data=df)
plt.title('Credit Card Ownership vs Churn')
plt.show()

# ==========================================
# NUMBER OF PRODUCTS ANALYSIS
# ==========================================

print("\nProducts Analysis")
print(pd.crosstab(df['NumOfProducts'], df['Exited']))

plt.figure(figsize=(8,5))
sns.countplot(x='NumOfProducts',
              hue='Exited',
              data=df)
plt.title('Products Used vs Churn')
plt.show()

# ==========================================
# AGE GROUP SEGMENTATION
# ==========================================

df['AgeGroup'] = pd.cut(
    df['Age'],
    bins=[18,30,40,50,60,100],
    labels=['18-30','31-40','41-50','51-60','60+']
)

print("\nAge Group Analysis")
print(pd.crosstab(df['AgeGroup'], df['Exited']))

plt.figure(figsize=(8,5))
sns.countplot(x='AgeGroup',
              hue='Exited',
              data=df)
plt.title('Churn by Age Group')
plt.show()

# ==========================================
# BALANCE SEGMENTATION
# ==========================================

df['BalanceSegment'] = pd.qcut(
    df['Balance'],
    q=4,
    labels=['Low','Medium','High','Very High']
)

print("\nBalance Segment Analysis")
print(pd.crosstab(df['BalanceSegment'], df['Exited']))

plt.figure(figsize=(8,5))
sns.countplot(x='BalanceSegment',
              hue='Exited',
              data=df)
plt.title('Churn by Balance Segment')
plt.show()

# ==========================================
# HIGH VALUE CUSTOMER ANALYSIS
# ==========================================

high_value = df[
    (df['Balance'] > df['Balance'].median()) &
    (df['EstimatedSalary'] > df['EstimatedSalary'].median())
]

high_churn = (
    high_value['Exited'].sum() /
    len(high_value)
) * 100

print("\nHigh Value Customers")
print(len(high_value))

print("High Value Customer Churn Rate:")
print(round(high_churn,2), "%")

# ==========================================
# CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(12,8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title('Correlation Heatmap')
plt.show()

# ==========================================
# TOP INSIGHTS
# ==========================================

print("\n===== PROJECT SUMMARY =====")
print("Total Customers :", len(df))
print("Churned Customers :", df['Exited'].sum())
print("Retained Customers :", len(df)-df['Exited'].sum())
print("Overall Churn Rate :", round(churn_rate,2), "%")
print("High Value Customer Churn Rate :", round(high_churn,2), "%")

# ==========================================
# SAVE ANALYSIS FILE
# ==========================================

summary = pd.DataFrame({
    'Metric': [
        'Total Customers',
        'Churned Customers',
        'Retained Customers',
        'Overall Churn Rate'
    ],
    'Value': [
        len(df),
        df['Exited'].sum(),
        len(df)-df['Exited'].sum(),
        round(churn_rate,2)
    ]
})

summary.to_csv(
    "Customer_Churn_Summary.csv",
    index=False
)

print("\nAnalysis Completed Successfully")
print("Summary file saved as Customer_Churn_Summary.csv")