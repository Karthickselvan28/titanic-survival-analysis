import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("IMPROVED TITLE ENGINEERING ANALYSIS")
print("="*60)

# Load the data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
submission_df = pd.read_csv('gender_submission.csv')

# Original title extraction function
def original_title_extraction(df):
    df = df.copy()
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    return df

# Improved title extraction function
def improved_title_extraction(df):
    df = df.copy()
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # First, handle the Mr. vs Master issue based on age
    # If someone has "Mr." but is under 18, change to "Master"
    df.loc[(df['Title'] == 'Mr') & (df['Age'] < 18), 'Title'] = 'Master'
    
    # If someone has "Master" but is 18 or older, change to "Mr"
    df.loc[(df['Title'] == 'Master') & (df['Age'] >= 18), 'Title'] = 'Mr'
    
    # Group rare titles
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    return df

# Feature engineering function
def feature_engineering(df, title_function):
    df = title_function(df)
    
    # Create family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Create is alone feature
    df['IsAlone'] = 0
    df.loc[df['FamilySize'] == 1, 'IsAlone'] = 1
    
    # Handle missing values
    df['Age'] = df.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df.groupby('Pclass')['Fare'].transform(lambda x: x.fillna(x.median()))
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    
    return df

print("\n1. COMPARING ORIGINAL vs IMPROVED TITLE EXTRACTION:")

# Process data with original method
train_original = feature_engineering(train_df, original_title_extraction)
test_original = feature_engineering(test_df, original_title_extraction)

# Process data with improved method
train_improved = feature_engineering(train_df, improved_title_extraction)
test_improved = feature_engineering(test_df, improved_title_extraction)

print("\nOriginal Title Distribution:")
print(train_original['Title'].value_counts())

print("\nImproved Title Distribution:")
print(train_improved['Title'].value_counts())

print("\n2. SURVIVAL RATES COMPARISON:")

print("\nOriginal Method - Survival Rates by Title:")
original_survival = train_original.groupby('Title')['Survived'].agg(['count', 'sum', 'mean']).round(3)
original_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(original_survival.sort_values('Survival_Rate', ascending=False))

print("\nImproved Method - Survival Rates by Title:")
improved_survival = train_improved.groupby('Title')['Survived'].agg(['count', 'sum', 'mean']).round(3)
improved_survival.columns = ['Total', 'Survived', 'Survival_Rate']
print(improved_survival.sort_values('Survival_Rate', ascending=False))

print("\n3. MR. vs MASTER ANALYSIS AFTER IMPROVEMENT:")

print("\nOriginal Method - Mr. vs Master:")
mr_master_orig = train_original[train_original['Title'].isin(['Mr', 'Master'])]
print(mr_master_orig.groupby(['Title', 'Sex'])['Age'].agg(['count', 'mean', 'min', 'max']).round(2))

print("\nImproved Method - Mr. vs Master:")
mr_master_imp = train_improved[train_improved['Title'].isin(['Mr', 'Master'])]
print(mr_master_imp.groupby(['Title', 'Sex'])['Age'].agg(['count', 'mean', 'min', 'max']).round(2))

print("\n4. MODEL PERFORMANCE COMPARISON:")

# Prepare features for both methods
feature_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 
                   'Title', 'FamilySize', 'IsAlone', 'FarePerPerson']

def prepare_data(train_data, test_data):
    X = train_data[feature_columns]
    y = train_data['Survived']
    X_test = test_data[feature_columns]
    
    # Encode categorical variables
    le_sex = LabelEncoder()
    le_embarked = LabelEncoder()
    le_title = LabelEncoder()
    
    X['Sex'] = le_sex.fit_transform(X['Sex'])
    X['Embarked'] = le_embarked.fit_transform(X['Embarked'])
    X['Title'] = le_title.fit_transform(X['Title'])
    
    X_test['Sex'] = le_sex.transform(X_test['Sex'])
    X_test['Embarked'] = le_embarked.transform(X_test['Embarked'])
    X_test['Title'] = le_title.transform(X_test['Title'])
    
    return X, y, X_test

# Prepare data for both methods
X_orig, y_orig, X_test_orig = prepare_data(train_original, test_original)
X_imp, y_imp, X_test_imp = prepare_data(train_improved, test_improved)

# Train models
print("\nTraining models...")

# Original method model
rf_orig = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=10, 
                                min_samples_leaf=4, random_state=42)
rf_orig.fit(X_orig, y_orig)
pred_orig = rf_orig.predict(X_test_orig)
acc_orig = accuracy_score(submission_df['Survived'], pred_orig)

# Improved method model
rf_imp = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=10, 
                               min_samples_leaf=4, random_state=42)
rf_imp.fit(X_imp, y_imp)
pred_imp = rf_imp.predict(X_test_imp)
acc_imp = accuracy_score(submission_df['Survived'], pred_imp)

print(f"\nModel Performance:")
print(f"Original Method Accuracy: {acc_orig:.4f}")
print(f"Improved Method Accuracy: {acc_imp:.4f}")
print(f"Improvement: {acc_imp - acc_orig:.4f}")

print("\n5. FEATURE IMPORTANCE COMPARISON:")

print("\nOriginal Method - Top 5 Features:")
orig_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': rf_orig.feature_importances_
}).sort_values('importance', ascending=False)
print(orig_importance.head())

print("\nImproved Method - Top 5 Features:")
imp_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': rf_imp.feature_importances_
}).sort_values('importance', ascending=False)
print(imp_importance.head())

print("\n6. DETAILED ANALYSIS OF CHANGES:")

# Find passengers whose titles changed
title_changes = train_df.copy()
title_changes['Original_Title'] = original_title_extraction(train_df)['Title']
title_changes['Improved_Title'] = improved_title_extraction(train_df)['Title']
title_changes['Title_Changed'] = title_changes['Original_Title'] != title_changes['Improved_Title']

changed_passengers = title_changes[title_changes['Title_Changed']]
print(f"\nPassengers whose titles changed: {len(changed_passengers)}")

if len(changed_passengers) > 0:
    print("\nExamples of title changes:")
    print(changed_passengers[['Name', 'Age', 'Sex', 'Original_Title', 'Improved_Title', 'Survived']].head(10))

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)

if acc_imp > acc_orig:
    print(f"✅ IMPROVED METHOD IS BETTER by {acc_imp - acc_orig:.4f}")
    print("The age-based title correction improved model performance!")
else:
    print(f"❌ ORIGINAL METHOD IS BETTER by {acc_orig - acc_imp:.4f}")
    print("The age-based title correction did not improve performance.")
