import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (8, 5)

df = sns.load_dataset('titanic')

print("--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n--- Data Structure & Types ---")
print(df.info())

print("\n--- Numerical Summary Statistics ---")
print(df.describe())

print("\n--- Categorical Value Counts ---")
print("Sex counts:\n", df['sex'].value_counts())
print("\nEmbarked counts:\n", df['embarked'].value_counts())

print("\n--- Survival Rate Grouped by Class and Gender ---")
pivot_survival = df.pivot_table(index='sex', columns='pclass', values='survived', aggfunc='mean')
print(pivot_survival)

missing_data = df.isnull().sum()
missing_pct = (missing_data / len(df)) * 100
missing_table = pd.DataFrame({'Missing Values': missing_data, 'Percentage (%)': missing_pct})
print("\n--- Missing Value Analysis ---")
print(missing_table[missing_table['Missing Values'] > 0])

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.histplot(df['age'].dropna(), kde=True, ax=axes[0, 0], color='skyblue', bins=30)
axes[0, 0].set_title('Distribution of Passenger Age')
axes[0, 0].set_xlabel('Age')

sns.countplot(data=df, x='sex', ax=axes[0, 1], palette='Set2')
axes[0, 1].set_title('Passenger Ratio by Gender')
axes[0, 1].set_xlabel('Sex')

survived_counts = df['survived'].value_counts()
axes[1, 0].pie(survived_counts, labels=['Did Not Survive (0)', 'Survived (1)'], 
               colors=['#ff9999','#66b3ff'], autopct='%1.1f%%', startangle=90)
axes[1, 0].set_title('Target Variable: Survival Distribution')

sns.barplot(data=df, x='pclass', y='survived', hue='sex', ax=axes[1, 1], palette='Set1')
axes[1, 1].set_title('Survival Rate by Pclass and Gender')
axes[1, 1].set_ylabel('Survival Rate')

plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
heatmap_data = df.pivot_table(index='embarked', columns='pclass', values='survived', aggfunc='mean')
sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu', fmt='.2f')
plt.title('Survival Rate Heatmap (Embarked vs. Pclass)')
plt.show()

df_clean = df.copy()

initial_rows = len(df_clean)
df_clean = df_clean.drop_duplicates()
print(f"\nRemoved {initial_rows - len(df_clean)} duplicate rows.")

df_clean = df_clean.drop(columns=['deck', 'embark_town', 'alive', 'class'])

df_clean['age'] = df_clean['age'].fillna(df_clean['age'].median())
df_clean['embarked'] = df_clean['embarked'].fillna(df_clean['embarked'].mode()[0])

df_clean['sex'] = df_clean['sex'].map({'male': 0, 'female': 1})
df_clean = pd.get_dummies(df_clean, columns=['embarked'], drop_first=True)

print("\n--- Cleaned Dataset Info ---")
print(df_clean.info())

overall_survival_rate = df['survived'].mean() * 100
female_survival_rate = df[df['sex'] == 'female']['survived'].mean() * 100
male_survival_rate = df[df['sex'] == 'male']['survived'].mean() * 100
pclass1_survival = df[df['pclass'] == 1]['survived'].mean() * 100
pclass3_survival = df[df['pclass'] == 3]['survived'].mean() * 100

print(f"\n1. Overall Survival Rate: {overall_survival_rate:.2f}%")
print(f"2. Pclass Survival Influence: Class 1 survival rate was {pclass1_survival:.2f}%, compared to {pclass3_survival:.2f}% in Class 3.")
print(f"3. Gender Influence: Female survival rate was {female_survival_rate:.2f}%, while Male survival rate was {male_survival_rate:.2f}%.")

df_clean['FamilySize'] = df_clean['sibsp'] + df_clean['parch'] + 1
df_clean['IsAlone'] = (df_clean['FamilySize'] == 1).astype(int)

print("\n--- Feature Engineering Output Sample ---")
print(df_clean[['sibsp', 'parch', 'FamilySize', 'IsAlone']].head())

plt.figure(figsize=(10, 6))
numeric_df = df_clean.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap of Numerical Features')
plt.show()

sns.pairplot(df_clean[['age', 'fare', 'FamilySize', 'survived']], hue='survived', palette='bwr')
plt.suptitle('Pairplot of Key Numerical Features', y=1.02)
plt.show()

def simple_decision_rule(row):
    if row['sex'] == 1 and row['pclass'] < 3:
        return 1
    return 0

df_clean['pred_survived'] = df_clean.apply(simple_decision_rule, axis=1)
accuracy = (df_clean['pred_survived'] == df_clean['survived']).mean() * 100

print(f"\nSimple Decision Rule Accuracy: {accuracy:.2f}%")