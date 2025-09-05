import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Load the data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Enhanced feature engineering function
def enhanced_feature_engineering(df):
    df = df.copy()
    
    # Extract title from name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # Family analysis with context
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Create family type categories
    df['FamilyType'] = 'Alone'
    df.loc[(df['SibSp'] > 0) & (df['Parch'] == 0), 'FamilyType'] = 'Siblings_Only'
    df.loc[(df['SibSp'] == 0) & (df['Parch'] > 0), 'FamilyType'] = 'Parents_Children_Only'
    df.loc[(df['SibSp'] > 0) & (df['Parch'] > 0), 'FamilyType'] = 'Mixed_Family'
    
    # Spouse vs Sibling analysis
    df['HasSpouse'] = 0
    df['HasSiblings'] = 0
    df.loc[(df['SibSp'] == 1) & (df['Parch'] == 0) & (df['Age'] >= 18), 'HasSpouse'] = 1
    df.loc[(df['SibSp'] > 1) | ((df['SibSp'] == 1) & (df['Parch'] > 0)), 'HasSiblings'] = 1
    
    # Parent vs Child analysis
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

# Process data with enhanced features
train_enhanced = enhanced_feature_engineering(train_df)
test_enhanced = enhanced_feature_engineering(test_df)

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

# Create enhanced predictions file
enhanced_submission = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Survived': pred_enhanced
})

enhanced_submission.to_csv('titanic_enhanced_predictions.csv', index=False)

print("Enhanced predictions saved to 'titanic_enhanced_predictions.csv'")
print(f"Enhanced model predicted {pred_enhanced.sum()} survivors out of {len(pred_enhanced)} passengers")
print(f"Enhanced model survival rate: {pred_enhanced.mean():.3f}")
