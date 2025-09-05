import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("TITANIC SURVIVAL PREDICTION MODEL")
print("="*60)

# Load the data
print("\n1. Loading data...")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
submission_df = pd.read_csv('gender_submission.csv')

print(f"Training data shape: {train_df.shape}")
print(f"Test data shape: {test_df.shape}")
print(f"Submission data shape: {submission_df.shape}")

# Feature Engineering Function
def feature_engineering(df):
    """Create new features and handle missing values"""
    df = df.copy()
    
    # Extract title from name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # Create family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Create is alone feature
    df['IsAlone'] = 0
    df.loc[df['FamilySize'] == 1, 'IsAlone'] = 1
    
    # Create age groups
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], labels=['Child', 'Teen', 'Young_Adult', 'Adult', 'Senior'])
    
    # Create fare groups
    df['FareGroup'] = pd.cut(df['Fare'], bins=[0, 10, 30, 100, 1000], labels=['Low', 'Medium', 'High', 'Very_High'])
    
    # Handle missing values
    # Age: Fill with median by title and class
    df['Age'] = df.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
    df['Age'] = df['Age'].fillna(df['Age'].median())
    
    # Embarked: Fill with mode
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    # Fare: Fill with median by class
    df['Fare'] = df.groupby('Pclass')['Fare'].transform(lambda x: x.fillna(x.median()))
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    
    # Create fare per person
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    
    return df

print("\n2. Feature engineering...")
train_processed = feature_engineering(train_df)
test_processed = feature_engineering(test_df)

# Select features for modeling
feature_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 
                   'Title', 'FamilySize', 'IsAlone', 'FarePerPerson']

# Prepare data
X = train_processed[feature_columns]
y = train_processed['Survived']
X_test = test_processed[feature_columns]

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

print(f"Features used: {feature_columns}")
print(f"Training data shape after preprocessing: {X.shape}")

# Split training data for validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n3. Training data split:")
print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Validation set: {X_val.shape[0]} samples")

# Scale features for algorithms that need it
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(random_state=42, probability=True)
}

print(f"\n4. Training and evaluating models...")

# Train and evaluate models
model_scores = {}
trained_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Use scaled data for Logistic Regression and SVM
    if name in ['Logistic Regression', 'SVM']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_val_scaled)
        y_pred_proba = model.predict_proba(X_val_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_val, y_pred)
    auc_score = roc_auc_score(y_val, y_pred_proba) if y_pred_proba is not None else None
    
    model_scores[name] = {
        'accuracy': accuracy,
        'auc': auc_score
    }
    trained_models[name] = model
    
    print(f"   Validation Accuracy: {accuracy:.4f}")
    if auc_score:
        print(f"   Validation AUC: {auc_score:.4f}")

# Cross-validation for best models
print(f"\n5. Cross-validation results...")
cv_scores = {}

for name, model in models.items():
    if name in ['Logistic Regression', 'SVM']:
        scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    else:
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    
    cv_scores[name] = scores
    print(f"   {name}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

# Hyperparameter tuning for best model
print(f"\n6. Hyperparameter tuning for Random Forest...")
rf_param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), 
                      rf_param_grid, cv=5, scoring='accuracy', n_jobs=-1)
rf_grid.fit(X_train, y_train)

print(f"   Best parameters: {rf_grid.best_params_}")
print(f"   Best CV score: {rf_grid.best_score_:.4f}")

# Train final model on full training data
print(f"\n7. Training final model on full dataset...")
final_model = rf_grid.best_estimator_
final_model.fit(X, y)

# Make predictions on test set
print(f"\n8. Making predictions on test set...")
test_predictions = final_model.predict(X_test)
test_predictions_proba = final_model.predict_proba(X_test)[:, 1]

# Create submission file
submission = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Survived': test_predictions
})

submission.to_csv('titanic_predictions.csv', index=False)
print(f"   Predictions saved to 'titanic_predictions.csv'")

# Compare with actual results
print(f"\n9. Comparing with actual results...")
actual_results = submission_df['Survived']
model_accuracy = accuracy_score(actual_results, test_predictions)
model_auc = roc_auc_score(actual_results, test_predictions_proba)

print(f"   Model Accuracy on Test Set: {model_accuracy:.4f}")
print(f"   Model AUC on Test Set: {model_auc:.4f}")

# Feature importance
print(f"\n10. Feature Importance Analysis...")
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': final_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
for idx, row in feature_importance.head(10).iterrows():
    print(f"   {row['feature']}: {row['importance']:.4f}")

# Detailed comparison
print(f"\n11. Detailed Comparison with Actual Results...")
comparison_df = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Actual': actual_results,
    'Predicted': test_predictions,
    'Correct': actual_results == test_predictions
})

print(f"\nConfusion Matrix:")
cm = confusion_matrix(actual_results, test_predictions)
print(cm)

print(f"\nClassification Report:")
print(classification_report(actual_results, test_predictions))

# Survival rate comparison
actual_survival_rate = actual_results.mean()
predicted_survival_rate = test_predictions.mean()
print(f"\nSurvival Rate Comparison:")
print(f"   Actual survival rate: {actual_survival_rate:.4f}")
print(f"   Predicted survival rate: {predicted_survival_rate:.4f}")

# Error analysis
print(f"\n12. Error Analysis...")
incorrect_predictions = comparison_df[~comparison_df['Correct']]
print(f"   Total incorrect predictions: {len(incorrect_predictions)}")
print(f"   False Positives (predicted survived, actually died): {len(incorrect_predictions[(incorrect_predictions['Actual'] == 0) & (incorrect_predictions['Predicted'] == 1)])}")
print(f"   False Negatives (predicted died, actually survived): {len(incorrect_predictions[(incorrect_predictions['Actual'] == 1) & (incorrect_predictions['Predicted'] == 0)])}")

print(f"\n" + "="*60)
print("MODEL TRAINING COMPLETE")
print("="*60)
print(f"Final Model: Random Forest with tuned hyperparameters")
print(f"Test Set Accuracy: {model_accuracy:.4f}")
print(f"Test Set AUC: {model_auc:.4f}")
print(f"Predictions saved to: titanic_predictions.csv")
