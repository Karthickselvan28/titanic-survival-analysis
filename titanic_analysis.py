import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

# Load the data
print("Loading Titanic dataset...")
df = pd.read_csv('train.csv')

print("="*60)
print("TITANIC DATASET DESCRIPTIVE ANALYSIS")
print("="*60)

# Basic dataset information
print(f"\n1. DATASET OVERVIEW")
print(f"   Total passengers: {len(df)}")
print(f"   Total features: {len(df.columns)}")
print(f"   Missing values: {df.isnull().sum().sum()}")

print(f"\n2. VARIABLE INFORMATION")
print(f"   Dependent Variable: Survived (0 = Died, 1 = Survived)")
print(f"   Independent Variables: {', '.join([col for col in df.columns if col not in ['Survived', 'PassengerId']])}")

# Data types and basic info
print(f"\n3. DATA TYPES AND BASIC STATISTICS")
print(df.info())

# Descriptive statistics for numerical variables
print(f"\n4. DESCRIPTIVE STATISTICS - NUMERICAL VARIABLES")
numerical_vars = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
print(df[numerical_vars].describe())

# Categorical variables analysis
print(f"\n5. CATEGORICAL VARIABLES ANALYSIS")
categorical_vars = ['Sex', 'Embarked', 'Pclass']
for var in categorical_vars:
    print(f"\n{var}:")
    print(df[var].value_counts())
    print(f"Missing values: {df[var].isnull().sum()}")

# Survival analysis
print(f"\n6. SURVIVAL ANALYSIS")
survival_rate = df['Survived'].mean()
print(f"Overall survival rate: {survival_rate:.3f} ({survival_rate*100:.1f}%)")
print(f"Total survived: {df['Survived'].sum()}")
print(f"Total died: {len(df) - df['Survived'].sum()}")

# Survival by different variables
print(f"\n7. SURVIVAL RATES BY INDEPENDENT VARIABLES")

# By Sex
print(f"\nBy Sex:")
sex_survival = df.groupby('Sex')['Survived'].agg(['count', 'sum', 'mean']).round(3)
sex_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(sex_survival)

# By Passenger Class
print(f"\nBy Passenger Class:")
class_survival = df.groupby('Pclass')['Survived'].agg(['count', 'sum', 'mean']).round(3)
class_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(class_survival)

# By Embarkation Port
print(f"\nBy Embarkation Port:")
embarked_survival = df.groupby('Embarked')['Survived'].agg(['count', 'sum', 'mean']).round(3)
embarked_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(embarked_survival)

# By Age Groups
print(f"\nBy Age Groups:")
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'])
age_survival = df.groupby('AgeGroup')['Survived'].agg(['count', 'sum', 'mean']).round(3)
age_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(age_survival)

# By Family Size (SibSp + Parch)
print(f"\nBy Family Size (SibSp + Parch):")
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1  # +1 for the passenger themselves
family_survival = df.groupby('FamilySize')['Survived'].agg(['count', 'sum', 'mean']).round(3)
family_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(family_survival)

# By Fare Groups
print(f"\nBy Fare Groups:")
df['FareGroup'] = pd.cut(df['Fare'], bins=[0, 10, 30, 100, 1000], labels=['Low', 'Medium', 'High', 'Very High'])
fare_survival = df.groupby('FareGroup')['Survived'].agg(['count', 'sum', 'mean']).round(3)
fare_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(fare_survival)

# Correlation analysis
print(f"\n8. CORRELATION ANALYSIS")
correlation_matrix = df[numerical_vars].corr()
print("Correlation with Survival:")
survival_corr = correlation_matrix['Survived'].sort_values(ascending=False)
for var, corr in survival_corr.items():
    if var != 'Survived':
        print(f"   {var}: {corr:.3f}")

# Missing data analysis
print(f"\n9. MISSING DATA ANALYSIS")
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_data,
    'Missing Percentage': missing_percent
})
print(missing_df[missing_df['Missing Count'] > 0])

# Statistical significance tests
print(f"\n10. STATISTICAL SIGNIFICANCE TESTS")

# Chi-square test for categorical variables
from scipy.stats import chi2_contingency

print(f"\nChi-square tests for categorical variables:")
for var in ['Sex', 'Pclass', 'Embarked']:
    contingency_table = pd.crosstab(df[var], df['Survived'])
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)
    print(f"   {var} vs Survived: χ² = {chi2:.3f}, p-value = {p_value:.6f}")

# T-test for numerical variables
print(f"\nT-tests for numerical variables:")
for var in ['Age', 'Fare', 'SibSp', 'Parch']:
    survived = df[df['Survived'] == 1][var].dropna()
    died = df[df['Survived'] == 0][var].dropna()
    t_stat, p_value = stats.ttest_ind(survived, died)
    print(f"   {var}: t-statistic = {t_stat:.3f}, p-value = {p_value:.6f}")

print(f"\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
