import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)

# Load the data
df = pd.read_csv('train.csv')

# Create age groups and family size for better analysis
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'])
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['FareGroup'] = pd.cut(df['Fare'], bins=[0, 10, 30, 100, 1000], labels=['Low', 'Medium', 'High', 'Very High'])

# Create a comprehensive visualization
fig, axes = plt.subplots(3, 3, figsize=(18, 15))
fig.suptitle('Titanic Survival Analysis - Key Relationships', fontsize=16, fontweight='bold')

# 1. Overall survival rate
axes[0,0].pie([df['Survived'].sum(), len(df) - df['Survived'].sum()], 
              labels=['Survived', 'Died'], 
              autopct='%1.1f%%', 
              colors=['lightgreen', 'lightcoral'])
axes[0,0].set_title('Overall Survival Rate')

# 2. Survival by Sex
sex_survival = df.groupby('Sex')['Survived'].mean()
axes[0,1].bar(sex_survival.index, sex_survival.values, color=['lightblue', 'pink'])
axes[0,1].set_title('Survival Rate by Sex')
axes[0,1].set_ylabel('Survival Rate')
for i, v in enumerate(sex_survival.values):
    axes[0,1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# 3. Survival by Passenger Class
class_survival = df.groupby('Pclass')['Survived'].mean()
axes[0,2].bar(class_survival.index, class_survival.values, color=['gold', 'silver', 'brown'])
axes[0,2].set_title('Survival Rate by Passenger Class')
axes[0,2].set_ylabel('Survival Rate')
axes[0,2].set_xlabel('Passenger Class')
for i, v in enumerate(class_survival.values):
    axes[0,2].text(i+1, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# 4. Survival by Age Groups
age_survival = df.groupby('AgeGroup')['Survived'].mean()
axes[1,0].bar(range(len(age_survival)), age_survival.values, color='lightgreen')
axes[1,0].set_title('Survival Rate by Age Groups')
axes[1,0].set_ylabel('Survival Rate')
axes[1,0].set_xticks(range(len(age_survival)))
axes[1,0].set_xticklabels(age_survival.index, rotation=45)
for i, v in enumerate(age_survival.values):
    if not np.isnan(v):
        axes[1,0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# 5. Survival by Family Size
family_survival = df.groupby('FamilySize')['Survived'].mean()
axes[1,1].bar(family_survival.index, family_survival.values, color='lightcoral')
axes[1,1].set_title('Survival Rate by Family Size')
axes[1,1].set_ylabel('Survival Rate')
axes[1,1].set_xlabel('Family Size')
for i, v in enumerate(family_survival.values):
    if not np.isnan(v):
        axes[1,1].text(family_survival.index[i], v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# 6. Survival by Embarkation Port
embarked_survival = df.groupby('Embarked')['Survived'].mean()
axes[1,2].bar(embarked_survival.index, embarked_survival.values, color=['lightblue', 'lightgreen', 'lightyellow'])
axes[1,2].set_title('Survival Rate by Embarkation Port')
axes[1,2].set_ylabel('Survival Rate')
axes[1,2].set_xlabel('Embarkation Port')
for i, v in enumerate(embarked_survival.values):
    axes[1,2].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# 7. Age distribution by survival
df_survived = df[df['Survived'] == 1]['Age'].dropna()
df_died = df[df['Survived'] == 0]['Age'].dropna()
axes[2,0].hist([df_survived, df_died], bins=20, alpha=0.7, label=['Survived', 'Died'], color=['lightgreen', 'lightcoral'])
axes[2,0].set_title('Age Distribution by Survival')
axes[2,0].set_xlabel('Age')
axes[2,0].set_ylabel('Frequency')
axes[2,0].legend()

# 8. Fare distribution by survival
df_survived_fare = df[df['Survived'] == 1]['Fare']
df_died_fare = df[df['Survived'] == 0]['Fare']
axes[2,1].hist([df_survived_fare, df_died_fare], bins=20, alpha=0.7, label=['Survived', 'Died'], color=['lightgreen', 'lightcoral'])
axes[2,1].set_title('Fare Distribution by Survival')
axes[2,1].set_xlabel('Fare')
axes[2,1].set_ylabel('Frequency')
axes[2,1].legend()

# 9. Correlation heatmap
numerical_vars = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
correlation_matrix = df[numerical_vars].corr()
im = axes[2,2].imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
axes[2,2].set_xticks(range(len(correlation_matrix.columns)))
axes[2,2].set_yticks(range(len(correlation_matrix.columns)))
axes[2,2].set_xticklabels(correlation_matrix.columns, rotation=45)
axes[2,2].set_yticklabels(correlation_matrix.columns)
axes[2,2].set_title('Correlation Matrix')

# Add correlation values to heatmap
for i in range(len(correlation_matrix.columns)):
    for j in range(len(correlation_matrix.columns)):
        text = axes[2,2].text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)

plt.tight_layout()
plt.savefig('titanic_survival_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Create additional detailed visualizations
fig2, axes2 = plt.subplots(2, 2, figsize=(15, 10))
fig2.suptitle('Detailed Survival Analysis', fontsize=16, fontweight='bold')

# 1. Survival by Sex and Class combination
sex_class_survival = df.groupby(['Sex', 'Pclass'])['Survived'].mean().unstack()
sex_class_survival.plot(kind='bar', ax=axes2[0,0], color=['gold', 'silver', 'brown'])
axes2[0,0].set_title('Survival Rate by Sex and Passenger Class')
axes2[0,0].set_ylabel('Survival Rate')
axes2[0,0].legend(title='Passenger Class')
axes2[0,0].tick_params(axis='x', rotation=0)

# 2. Survival by Age and Sex
df_clean = df.dropna(subset=['Age'])
age_sex_survival = df_clean.groupby([pd.cut(df_clean['Age'], bins=10), 'Sex'])['Survived'].mean().unstack()
age_sex_survival.plot(kind='bar', ax=axes2[0,1], color=['lightblue', 'pink'])
axes2[0,1].set_title('Survival Rate by Age Groups and Sex')
axes2[0,1].set_ylabel('Survival Rate')
axes2[0,1].legend(title='Sex')
axes2[0,1].tick_params(axis='x', rotation=45)

# 3. SibSp vs Parch scatter plot colored by survival
scatter = axes2[1,0].scatter(df['SibSp'], df['Parch'], c=df['Survived'], cmap='RdYlGn', alpha=0.6)
axes2[1,0].set_xlabel('SibSp (Siblings/Spouses)')
axes2[1,0].set_ylabel('Parch (Parents/Children)')
axes2[1,0].set_title('SibSp vs Parch (colored by Survival)')
plt.colorbar(scatter, ax=axes2[1,0], label='Survived')

# 4. Fare vs Age scatter plot colored by survival
scatter2 = axes2[1,1].scatter(df['Age'], df['Fare'], c=df['Survived'], cmap='RdYlGn', alpha=0.6)
axes2[1,1].set_xlabel('Age')
axes2[1,1].set_ylabel('Fare')
axes2[1,1].set_title('Age vs Fare (colored by Survival)')
plt.colorbar(scatter2, ax=axes2[1,1], label='Survived')

plt.tight_layout()
plt.savefig('titanic_detailed_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualizations saved as 'titanic_survival_analysis.png' and 'titanic_detailed_analysis.png'")
