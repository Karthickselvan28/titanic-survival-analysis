import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Load the data and recreate the model for visualization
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
    df['Age'] = df.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df.groupby('Pclass')['Fare'].transform(lambda x: x.fillna(x.median()))
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    
    return df

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
submission_df = pd.read_csv('gender_submission.csv')

# Process data
train_processed = feature_engineering(train_df)
test_processed = feature_engineering(test_df)

# Prepare features
feature_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 
                   'Title', 'FamilySize', 'IsAlone', 'FarePerPerson']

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

# Train the best model
rf_param_grid = {
    'n_estimators': [100],
    'max_depth': [10],
    'min_samples_split': [10],
    'min_samples_leaf': [4]
}

rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), 
                      rf_param_grid, cv=5, scoring='accuracy', n_jobs=-1)
rf_grid.fit(X, y)

# Make predictions
test_predictions = rf_grid.predict(X_test)
test_predictions_proba = rf_grid.predict_proba(X_test)[:, 1]
actual_results = submission_df['Survived']

# Create visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Titanic Survival Prediction Model - Performance Analysis', fontsize=16, fontweight='bold')

# 1. Confusion Matrix
cm = confusion_matrix(actual_results, test_predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
axes[0,0].set_title('Confusion Matrix')
axes[0,0].set_xlabel('Predicted')
axes[0,0].set_ylabel('Actual')

# 2. ROC Curve
fpr, tpr, _ = roc_curve(actual_results, test_predictions_proba)
roc_auc = auc(fpr, tpr)
axes[0,1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
axes[0,1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[0,1].set_xlim([0.0, 1.0])
axes[0,1].set_ylim([0.0, 1.05])
axes[0,1].set_xlabel('False Positive Rate')
axes[0,1].set_ylabel('True Positive Rate')
axes[0,1].set_title('ROC Curve')
axes[0,1].legend(loc="lower right")

# 3. Feature Importance
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': rf_grid.best_estimator_.feature_importances_
}).sort_values('importance', ascending=True)

axes[0,2].barh(feature_importance['feature'], feature_importance['importance'])
axes[0,2].set_title('Feature Importance')
axes[0,2].set_xlabel('Importance')

# 4. Prediction Distribution
prediction_comparison = pd.DataFrame({
    'Actual': actual_results,
    'Predicted': test_predictions,
    'Probability': test_predictions_proba
})

axes[1,0].hist([prediction_comparison[prediction_comparison['Actual'] == 0]['Probability'],
                prediction_comparison[prediction_comparison['Actual'] == 1]['Probability']],
               bins=20, alpha=0.7, label=['Actually Died', 'Actually Survived'], 
               color=['red', 'green'])
axes[1,0].set_title('Prediction Probability Distribution')
axes[1,0].set_xlabel('Predicted Survival Probability')
axes[1,0].set_ylabel('Frequency')
axes[1,0].legend()

# 5. Accuracy by Passenger Class
class_accuracy = []
for pclass in [1, 2, 3]:
    mask = test_processed['Pclass'] == pclass
    if mask.sum() > 0:
        class_acc = accuracy_score(actual_results[mask], test_predictions[mask])
        class_accuracy.append(class_acc)
    else:
        class_accuracy.append(0)

axes[1,1].bar(['1st Class', '2nd Class', '3rd Class'], class_accuracy, color=['gold', 'silver', 'brown'])
axes[1,1].set_title('Accuracy by Passenger Class')
axes[1,1].set_ylabel('Accuracy')
axes[1,1].set_ylim([0, 1])
for i, v in enumerate(class_accuracy):
    axes[1,1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# 6. Accuracy by Sex
sex_accuracy = []
for sex in ['male', 'female']:
    mask = test_processed['Sex'] == sex
    if mask.sum() > 0:
        sex_acc = accuracy_score(actual_results[mask], test_predictions[mask])
        sex_accuracy.append(sex_acc)
    else:
        sex_accuracy.append(0)

axes[1,2].bar(['Male', 'Female'], sex_accuracy, color=['lightblue', 'pink'])
axes[1,2].set_title('Accuracy by Sex')
axes[1,2].set_ylabel('Accuracy')
axes[1,2].set_ylim([0, 1])
for i, v in enumerate(sex_accuracy):
    axes[1,2].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('model_performance_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Create detailed performance metrics
print("="*60)
print("DETAILED MODEL PERFORMANCE METRICS")
print("="*60)

accuracy = accuracy_score(actual_results, test_predictions)
print(f"Overall Accuracy: {accuracy:.4f}")

# Precision, Recall, F1-Score
from sklearn.metrics import precision_score, recall_score, f1_score
precision = precision_score(actual_results, test_predictions)
recall = recall_score(actual_results, test_predictions)
f1 = f1_score(actual_results, test_predictions)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"AUC-ROC: {roc_auc:.4f}")

# Error analysis by different groups
print(f"\nError Analysis by Groups:")
print(f"{'Group':<20} {'Total':<8} {'Correct':<8} {'Accuracy':<10}")
print("-" * 50)

# By Sex
for sex in ['male', 'female']:
    mask = test_processed['Sex'] == sex
    if mask.sum() > 0:
        total = mask.sum()
        correct = (actual_results[mask] == test_predictions[mask]).sum()
        acc = correct / total
        print(f"{sex.capitalize():<20} {total:<8} {correct:<8} {acc:<10.4f}")

# By Class
for pclass in [1, 2, 3]:
    mask = test_processed['Pclass'] == pclass
    if mask.sum() > 0:
        total = mask.sum()
        correct = (actual_results[mask] == test_predictions[mask]).sum()
        acc = correct / total
        print(f"Class {pclass:<20} {total:<8} {correct:<8} {acc:<10.4f}")

print(f"\nVisualization saved as 'model_performance_analysis.png'")
