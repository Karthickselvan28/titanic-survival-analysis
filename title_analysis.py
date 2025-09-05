import pandas as pd
import numpy as np

# Load the data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print("="*60)
print("TITLE EXTRACTION ANALYSIS")
print("="*60)

# Function to extract titles (same as in our model)
def extract_titles(df):
    df = df.copy()
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    return df

# Extract titles from both datasets
train_with_titles = extract_titles(train_df)
test_with_titles = extract_titles(test_df)

print("\n1. TITLE DISTRIBUTION IN TRAINING DATA:")
title_counts = train_with_titles['Title'].value_counts()
print(title_counts)

print("\n2. TITLE DISTRIBUTION IN TEST DATA:")
test_title_counts = test_with_titles['Title'].value_counts()
print(test_title_counts)

print("\n3. MR. vs MASTER ANALYSIS:")
print("\nTraining Data - Mr. vs Master by Age and Sex:")
mr_master_train = train_with_titles[train_with_titles['Title'].isin(['Mr', 'Master'])]
print(mr_master_train.groupby(['Title', 'Sex'])['Age'].agg(['count', 'mean', 'min', 'max']).round(2))

print("\nTest Data - Mr. vs Master by Age and Sex:")
mr_master_test = test_with_titles[test_with_titles['Title'].isin(['Mr', 'Master'])]
print(mr_master_test.groupby(['Title', 'Sex'])['Age'].agg(['count', 'mean', 'min', 'max']).round(2))

print("\n4. SURVIVAL RATES BY TITLE:")
title_survival = train_with_titles.groupby('Title')['Survived'].agg(['count', 'sum', 'mean']).round(3)
title_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(title_survival.sort_values('Survival_Rate', ascending=False))

print("\n5. DETAILED MR. vs MASTER SURVIVAL ANALYSIS:")
mr_master_survival = train_with_titles[train_with_titles['Title'].isin(['Mr', 'Master'])]
mr_master_analysis = mr_master_survival.groupby(['Title', 'Sex'])['Survived'].agg(['count', 'sum', 'mean']).round(3)
mr_master_analysis.columns = ['Total', 'Survived', 'Survival_Rate']
print(mr_master_analysis)

print("\n6. AGE DISTRIBUTION FOR MR. vs MASTER:")
print("\nMr. (Adult Males) Age Distribution:")
mr_ages = train_with_titles[train_with_titles['Title'] == 'Mr']['Age'].dropna()
print(f"   Count: {len(mr_ages)}")
print(f"   Mean Age: {mr_ages.mean():.1f}")
print(f"   Age Range: {mr_ages.min():.1f} - {mr_ages.max():.1f}")
print(f"   Under 18: {(mr_ages < 18).sum()} ({(mr_ages < 18).mean()*100:.1f}%)")

print("\nMaster (Young Males) Age Distribution:")
master_ages = train_with_titles[train_with_titles['Title'] == 'Master']['Age'].dropna()
print(f"   Count: {len(master_ages)}")
print(f"   Mean Age: {master_ages.mean():.1f}")
print(f"   Age Range: {master_ages.min():.1f} - {master_ages.max():.1f}")
print(f"   Over 18: {(master_ages > 18).sum()} ({(master_ages > 18).mean()*100:.1f}%)")

print("\n7. POTENTIAL ISSUES CHECK:")
print("\nChecking for Mr. titles with age < 18:")
young_mr = train_with_titles[(train_with_titles['Title'] == 'Mr') & (train_with_titles['Age'] < 18)]
print(f"   Found {len(young_mr)} Mr. titles with age < 18")
if len(young_mr) > 0:
    print("   These should probably be 'Master':")
    print(young_mr[['Name', 'Age', 'Sex', 'Survived']].head())

print("\nChecking for Master titles with age >= 18:")
old_master = train_with_titles[(train_with_titles['Title'] == 'Master') & (train_with_titles['Age'] >= 18)]
print(f"   Found {len(old_master)} Master titles with age >= 18")
if len(old_master) > 0:
    print("   These should probably be 'Mr.':")
    print(old_master[['Name', 'Age', 'Sex', 'Survived']].head())

print("\n8. TITLE FEATURE ENGINEERING IN OUR MODEL:")
print("Our model processes titles as follows:")
print("- Mr. → stays as 'Mr'")
print("- Master → stays as 'Master'")
print("- Mrs. → stays as 'Mrs'")
print("- Miss → stays as 'Miss'")
print("- Other titles → grouped as 'Rare'")

# Check how titles are encoded in our model
from sklearn.preprocessing import LabelEncoder

# Simulate the title processing from our model
def process_titles_for_model(df):
    df = df.copy()
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    return df

processed_train = process_titles_for_model(train_df)
processed_test = process_titles_for_model(test_df)

print("\n9. PROCESSED TITLE DISTRIBUTION:")
print("Training Data:")
print(processed_train['Title'].value_counts())
print("\nTest Data:")
print(processed_test['Title'].value_counts())

# Encode titles to see the numerical values
le_title = LabelEncoder()
all_titles = pd.concat([processed_train['Title'], processed_test['Title']]).unique()
le_title.fit(all_titles)

print("\n10. TITLE ENCODING MAPPING:")
title_mapping = dict(zip(le_title.classes_, le_title.transform(le_title.classes_)))
for title, code in sorted(title_mapping.items(), key=lambda x: x[1]):
    print(f"   {title}: {code}")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
