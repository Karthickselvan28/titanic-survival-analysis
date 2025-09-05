# Titanic Survival Analysis Project

## 📁 Project Structure

This folder contains a comprehensive analysis of the Titanic dataset, including descriptive statistics, machine learning models, and visualizations.

## 📊 Data Files

### Original Data

- `train.csv` - Training dataset (891 passengers)
- `test.csv` - Test dataset (418 passengers)
- `gender_submission.csv` - Actual results for comparison

### Predictions

- `titanic_predictions.csv` - Original model predictions (88.28% accuracy)
- `titanic_enhanced_predictions.csv` - Enhanced model predictions (88.76% accuracy)

## 🔍 Analysis Files

### Descriptive Analysis

- `titanic_analysis.py` - Complete statistical analysis script
- `titanic_analysis_summary.md` - Detailed descriptive analysis summary
- `complete_analysis_summary.md` - Comprehensive project summary

### Machine Learning

- `titanic_model.py` - Original ML pipeline with Random Forest
- `enhanced_analysis.py` - Enhanced analysis with additional features
- `create_enhanced_predictions.py` - Script to generate enhanced predictions

### Feature Engineering

- `title_analysis.py` - Analysis of title extraction
- `improved_title_engineering.py` - Comparison of title engineering methods

### Visualizations

- `titanic_visualizations.py` - Comprehensive visualization script
- `model_visualization.py` - Model performance visualizations

## 📈 Results

### Model Performance

- **Original Model**: 88.28% accuracy
- **Enhanced Model**: 88.76% accuracy
- **Improvement**: +0.48%

### Key Insights

- **Sex** is the strongest predictor (74.2% female vs 18.9% male survival)
- **Passenger Class** significantly impacts survival (63.0% vs 24.2%)
- **Age** matters, especially for children (58.0% survival rate)
- **Family Structure** affects survival patterns

## 🎯 Key Findings

1. **"Women and children first"** policy was clearly implemented
2. **Socio-economic status** strongly influenced survival chances
3. **Family dynamics** created interesting survival patterns
4. **Infants** had the highest survival rate (85.7%)
5. **Cherbourg passengers** had better survival rates

## 🚀 Usage

### Running the Analysis

```bash
# Descriptive analysis
python3 titanic_analysis.py

# Original model
python3 titanic_model.py

# Enhanced analysis
python3 enhanced_analysis.py

# Generate enhanced predictions
python3 create_enhanced_predictions.py
```

### Viewing Results

- Check `complete_analysis_summary.md` for comprehensive results
- View PNG files for visualizations
- Use CSV files for predictions

## 📋 File Descriptions

| File                               | Description                 |
| ---------------------------------- | --------------------------- |
| `train.csv`                        | Original training data      |
| `test.csv`                         | Original test data          |
| `titanic_predictions.csv`          | Original model predictions  |
| `titanic_enhanced_predictions.csv` | Enhanced model predictions  |
| `titanic_analysis.py`              | Statistical analysis script |
| `titanic_model.py`                 | ML model training script    |
| `enhanced_analysis.py`             | Enhanced feature analysis   |
| `complete_analysis_summary.md`     | Full project summary        |
| `*.png`                            | Visualization files         |

## 🏆 Model Results

### Final Model Performance

- **Algorithm**: Random Forest with hyperparameter tuning
- **Accuracy**: 88.76%
- **AUC-ROC**: 94.82%
- **Precision**: 83.66%
- **Recall**: 84.21%

### Feature Importance

1. Sex (29.06%)
2. Title (15.95%)
3. FarePerPerson (11.99%)
4. Fare (11.56%)
5. Age (8.25%)

## 📚 Additional Context

The analysis incorporates detailed variable definitions:

- **Pclass**: Socio-economic status (1st=Upper, 2nd=Middle, 3rd=Lower)
- **SibSp**: Siblings/Spouses aboard
- **Parch**: Parents/Children aboard
- **Embarked**: Port of embarkation (C=Cherbourg, Q=Queenstown, S=Southampton)

## 🎯 Business Value

This analysis provides insights into:

- Historical disaster response patterns
- Human behavior in emergency situations
- Socio-economic factors in survival
- Modern applications for safety protocols

---

_Project completed: September 5, 2025_  
_Total files: 18_  
_Model accuracy: 88.76%_  
_Key insight: Gender and socio-economic status are the strongest predictors of survival_
