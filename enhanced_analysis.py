import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("ENHANCED TITANIC ANALYSIS WITH DETAILED VARIABLE CONTEXT")
print("="*70)

# Load the data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
submission_df = pd.read_csv('gender_submission.csv')

print("\n1. VARIABLE DEFINITIONS AND CONTEXT:")
print("="*50)
print("Pclass: Socio-economic status proxy")
print("  1st = Upper class")
print("  2nd = Middle class") 
print("  3rd = Lower class")
print("\nAge: Fractional if < 1 year, estimated ages end in .5")
print("\nSibSp: Siblings/Spouses aboard")
print("  Sibling = brother, sister, stepbrother, stepsister")
print("  Spouse = husband, wife (mistresses/fiancés ignored)")
print("\nParch: Parents/Children aboard")
print("  Parent = mother, father")
print("  Child = daughter, son, stepdaughter, stepson")
print("  Note: Some children traveled with nanny only (parch=0)")
print("\nEmbarked: Port of Embarkation")
print("  C = Cherbourg, Q = Queenstown, S = Southampton")

# Enhanced feature engineering with context
def enhanced_feature_engineering(df):
    df = df.copy()
    
    # Extract title from name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # Family analysis with context
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1  # +1 for the passenger themselves
    
    # Create family type categories
    df['FamilyType'] = 'Alone'
    df.loc[(df['SibSp'] > 0) & (df['Parch'] == 0), 'FamilyType'] = 'Siblings_Only'
    df.loc[(df['SibSp'] == 0) & (df['Parch'] > 0), 'FamilyType'] = 'Parents_Children_Only'
    df.loc[(df['SibSp'] > 0) & (df['Parch'] > 0), 'FamilyType'] = 'Mixed_Family'
    
    # Spouse vs Sibling analysis (when SibSp > 0)
    df['HasSpouse'] = 0
    df['HasSiblings'] = 0
    # We can't perfectly distinguish, but we can make educated guesses
    # Adults with SibSp=1 and no children might be more likely to have spouse
    df.loc[(df['SibSp'] == 1) & (df['Parch'] == 0) & (df['Age'] >= 18), 'HasSpouse'] = 1
    df.loc[(df['SibSp'] > 1) | ((df['SibSp'] == 1) & (df['Parch'] > 0)), 'HasSiblings'] = 1
    
    # Parent vs Child analysis (when Parch > 0)
    df['IsParent'] = 0
    df['IsChild'] = 0
    df.loc[(df['Parch'] > 0) & (df['Age'] >= 18), 'IsParent'] = 1
    df.loc[(df['Parch'] > 0) & (df['Age'] < 18), 'IsChild'] = 1
    
    # Age groups with more granularity
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 1, 5, 12, 18, 25, 35, 50, 65, 100], 
                           labels=['Infant', 'Toddler', 'Child', 'Teen', 'Young_Adult', 'Adult', 'Middle_Age', 'Senior', 'Elderly'])
    
    # Socio-economic status analysis
    df['SES_Level'] = df['Pclass'].map({1: 'Upper', 2: 'Middle', 3: 'Lower'})
    
    # Fare analysis with context
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    df['FareGroup'] = pd.cut(df['Fare'], bins=[0, 10, 30, 100, 1000], labels=['Low', 'Medium', 'High', 'Very_High'])
    
    # Embarkation analysis with context
    df['Embarkation_Port'] = df['Embarked'].map({'C': 'Cherbourg', 'Q': 'Queenstown', 'S': 'Southampton'})
    
    # Handle missing values
    df['Age'] = df.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df.groupby('Pclass')['Fare'].transform(lambda x: x.fillna(x.median()))
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    
    return df

print("\n2. ENHANCED FEATURE ENGINEERING:")
print("="*50)

# Process data with enhanced features
train_enhanced = enhanced_feature_engineering(train_df)
test_enhanced = enhanced_feature_engineering(test_df)

print("New features created:")
print("- FamilyType: Alone, Siblings_Only, Parents_Children_Only, Mixed_Family")
print("- HasSpouse: Binary indicator for likely spouse")
print("- HasSiblings: Binary indicator for likely siblings")
print("- IsParent: Binary indicator for parents")
print("- IsChild: Binary indicator for children")
print("- AgeGroup: More granular age categories")
print("- SES_Level: Socio-economic status labels")
print("- Embarkation_Port: Port names instead of codes")

print("\n3. FAMILY STRUCTURE ANALYSIS:")
print("="*50)

family_analysis = train_enhanced.groupby('FamilyType')['Survived'].agg(['count', 'sum', 'mean']).round(3)
family_analysis.columns = ['Total', 'Survived', 'Survival_Rate']
print("Survival rates by family type:")
print(family_analysis.sort_values('Survival_Rate', ascending=False))

print("\n4. SPOUSE vs SIBLING ANALYSIS:")
print("="*50)
spouse_sibling_analysis = train_enhanced.groupby(['HasSpouse', 'HasSiblings'])['Survived'].agg(['count', 'sum', 'mean']).round(3)
spouse_sibling_analysis.columns = ['Total', 'Survived', 'Survival_Rate']
print("Survival rates by relationship type:")
print(spouse_sibling_analysis)

print("\n5. PARENT vs CHILD ANALYSIS:")
print("="*50)
parent_child_analysis = train_enhanced.groupby(['IsParent', 'IsChild'])['Survived'].agg(['count', 'sum', 'mean']).round(3)
parent_child_analysis.columns = ['Total', 'Survived', 'Survival_Rate']
print("Survival rates by parent/child status:")
print(parent_child_analysis)

print("\n6. AGE GROUP ANALYSIS (ENHANCED):")
print("="*50)
age_group_analysis = train_enhanced.groupby('AgeGroup')['Survived'].agg(['count', 'sum', 'mean']).round(3)
age_group_analysis.columns = ['Total', 'Survived', 'Survival_Rate']
print("Survival rates by detailed age groups:")
print(age_group_analysis.sort_values('Survival_Rate', ascending=False))

print("\n7. SOCIO-ECONOMIC STATUS ANALYSIS:")
print("="*50)
ses_analysis = train_enhanced.groupby('SES_Level')['Survived'].agg(['count', 'sum', 'mean']).round(3)
ses_analysis.columns = ['Total', 'Survived', 'Survival_Rate']
print("Survival rates by socio-economic status:")
print(ses_analysis.sort_values('Survival_Rate', ascending=False))

print("\n8. EMBARKATION PORT ANALYSIS:")
print("="*50)
embarkation_analysis = train_enhanced.groupby('Embarkation_Port')['Survived'].agg(['count', 'sum', 'mean']).round(3)
embarkation_analysis.columns = ['Total', 'Survived', 'Survival_Rate']
print("Survival rates by embarkation port:")
print(embarkation_analysis.sort_values('Survival_Rate', ascending=False))

print("\n9. MODEL PERFORMANCE WITH ENHANCED FEATURES:")
print("="*50)

# Prepare enhanced features for modeling
enhanced_features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 
                     'Title', 'FamilySize', 'FamilyType', 'HasSpouse', 'HasSiblings', 
                     'IsParent', 'IsChild', 'FarePerPerson']

# Select features that exist in both datasets
available_features = [col for col in enhanced_features if col in train_enhanced.columns and col in test_enhanced.columns]

X_enhanced = train_enhanced[available_features]
y_enhanced = train_enhanced['Survived']
X_test_enhanced = test_enhanced[available_features]

# Encode categorical variables
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
le_title = LabelEncoder()
le_family_type = LabelEncoder()

X_enhanced['Sex'] = le_sex.fit_transform(X_enhanced['Sex'])
X_enhanced['Embarked'] = le_embarked.fit_transform(X_enhanced['Embarked'])
X_enhanced['Title'] = le_title.fit_transform(X_enhanced['Title'])
X_enhanced['FamilyType'] = le_family_type.fit_transform(X_enhanced['FamilyType'])

X_test_enhanced['Sex'] = le_sex.transform(X_test_enhanced['Sex'])
X_test_enhanced['Embarked'] = le_embarked.transform(X_test_enhanced['Embarked'])
X_test_enhanced['Title'] = le_title.transform(X_test_enhanced['Title'])
X_test_enhanced['FamilyType'] = le_family_type.transform(X_test_enhanced['FamilyType'])

# Train enhanced model
rf_enhanced = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=10, 
                                   min_samples_leaf=4, random_state=42)
rf_enhanced.fit(X_enhanced, y_enhanced)
pred_enhanced = rf_enhanced.predict(X_test_enhanced)
acc_enhanced = accuracy_score(submission_df['Survived'], pred_enhanced)

print(f"Enhanced Model Accuracy: {acc_enhanced:.4f}")

print("\n10. FEATURE IMPORTANCE (ENHANCED MODEL):")
print("="*50)
enhanced_importance = pd.DataFrame({
    'feature': available_features,
    'importance': rf_enhanced.feature_importances_
}).sort_values('importance', ascending=False)
print("Top 10 most important features:")
print(enhanced_importance.head(10))

print("\n11. KEY INSIGHTS FROM ENHANCED ANALYSIS:")
print("="*50)

# Family structure insights
alone_survival = train_enhanced[train_enhanced['FamilyType'] == 'Alone']['Survived'].mean()
mixed_family_survival = train_enhanced[train_enhanced['FamilyType'] == 'Mixed_Family']['Survived'].mean()

print(f"1. Family Structure Impact:")
print(f"   - Alone passengers: {alone_survival:.3f} survival rate")
print(f"   - Mixed families: {mixed_family_survival:.3f} survival rate")

# Age insights
infant_survival = train_enhanced[train_enhanced['AgeGroup'] == 'Infant']['Survived'].mean()
child_survival = train_enhanced[train_enhanced['AgeGroup'] == 'Child']['Survived'].mean()

print(f"\n2. Age Group Insights:")
print(f"   - Infants (< 1 year): {infant_survival:.3f} survival rate")
print(f"   - Children (1-12 years): {child_survival:.3f} survival rate")

# Socio-economic insights
upper_survival = train_enhanced[train_enhanced['SES_Level'] == 'Upper']['Survived'].mean()
lower_survival = train_enhanced[train_enhanced['SES_Level'] == 'Lower']['Survived'].mean()

print(f"\n3. Socio-Economic Status Impact:")
print(f"   - Upper class: {upper_survival:.3f} survival rate")
print(f"   - Lower class: {lower_survival:.3f} survival rate")

# Embarkation insights
cherbourg_survival = train_enhanced[train_enhanced['Embarkation_Port'] == 'Cherbourg']['Survived'].mean()
southampton_survival = train_enhanced[train_enhanced['Embarkation_Port'] == 'Southampton']['Survived'].mean()

print(f"\n4. Embarkation Port Impact:")
print(f"   - Cherbourg: {cherbourg_survival:.3f} survival rate")
print(f"   - Southampton: {southampton_survival:.3f} survival rate")

print("\n" + "="*70)
print("ENHANCED ANALYSIS COMPLETE")
print("="*70)
print("The additional variable context provides deeper insights into:")
print("- Family dynamics and survival patterns")
print("- Socio-economic status impact")
print("- Age-related survival differences")
print("- Geographic patterns in survival rates")
