# Titanic Survival Analysis - Key Findings

## Dataset Overview

- **Total passengers**: 891
- **Overall survival rate**: 38.4% (342 survived, 549 died)
- **Missing data**: 866 missing values across all variables
- **Key missing data**: Age (177 missing, 19.9%), Cabin (687 missing, 77.1%)

## Key Predictors of Survival

### 1. **Sex (Most Important Predictor)**

- **Female survival rate**: 74.2% (233 out of 314)
- **Male survival rate**: 18.9% (109 out of 577)
- **Statistical significance**: χ² = 260.717, p < 0.001
- **Insight**: "Women and children first" policy was clearly followed

### 2. **Passenger Class (Strong Predictor)**

- **1st Class**: 63.0% survival rate (136 out of 216)
- **2nd Class**: 47.3% survival rate (87 out of 184)
- **3rd Class**: 24.2% survival rate (119 out of 491)
- **Statistical significance**: χ² = 102.889, p < 0.001
- **Insight**: Higher class passengers had better access to lifeboats

### 3. **Fare (Strong Predictor)**

- **Correlation with survival**: 0.257 (positive)
- **Statistical significance**: t = 7.939, p < 0.001
- **Fare groups survival rates**:
  - Very High (>100): 73.6%
  - High (30-100): 53.6%
  - Medium (10-30): 43.3%
  - Low (<10): 20.6%
- **Insight**: Higher fare correlates with better survival chances

### 4. **Age (Moderate Predictor)**

- **Correlation with survival**: -0.077 (negative)
- **Statistical significance**: t = -2.067, p = 0.039
- **Age group survival rates**:
  - Children (0-12): 58.0%
  - Teens (13-18): 42.9%
  - Young Adults (19-35): 38.3%
  - Adults (36-60): 40.0%
  - Seniors (60+): 22.7%
- **Insight**: Children had the highest survival rate, seniors the lowest

### 5. **Family Size (Moderate Predictor)**

- **Family size survival rates**:
  - Size 1 (alone): 30.4%
  - Size 2: 55.3%
  - Size 3: 57.8%
  - Size 4: 72.4%
  - Size 5+: 20.0% or less
- **Insight**: Small families (2-4 members) had better survival rates

### 6. **Embarkation Port (Weak Predictor)**

- **Cherbourg (C)**: 55.4% survival rate
- **Queenstown (Q)**: 39.0% survival rate
- **Southampton (S)**: 33.7% survival rate
- **Statistical significance**: χ² = 26.489, p < 0.001
- **Insight**: Port of embarkation may reflect socio-economic status

## Statistical Insights

### Strongest Correlations with Survival:

1. **Fare**: 0.257 (positive)
2. **Pclass**: -0.338 (negative - lower class number = higher survival)
3. **Parch**: 0.082 (positive - having parents/children on board)
4. **Age**: -0.077 (negative)
5. **SibSp**: -0.035 (negative - having siblings/spouses)

### Key Patterns:

1. **"Women and children first"** was clearly implemented
2. **Socio-economic status** (class, fare) strongly influenced survival
3. **Family dynamics** mattered - small families fared better than large ones
4. **Age effect** was significant but not as strong as sex or class

## Data Quality Issues

- **Age**: 19.9% missing (177 passengers)
- **Cabin**: 77.1% missing (687 passengers)
- **Embarked**: 0.2% missing (2 passengers)

## Recommendations for Modeling

1. **Feature Engineering**:

   - Create age groups (already done)
   - Create family size variable (already done)
   - Extract title from names (Mr., Mrs., Miss, Master)
   - Create fare groups

2. **Key Features to Include**:

   - Sex (most important)
   - Passenger Class
   - Fare
   - Age (with imputation for missing values)
   - Family Size
   - Embarkation Port

3. **Missing Data Handling**:
   - Impute age using median by sex and class
   - Consider cabin information if available
   - Handle embarked missing values

## Business Insights

1. **Gender bias**: Clear evidence of gender-based rescue priority
2. **Class discrimination**: Economic status significantly affected survival
3. **Family effect**: Small families had survival advantages
4. **Age factor**: Children were prioritized, elderly were disadvantaged

This analysis provides a strong foundation for building a predictive model to determine survival likelihood based on passenger characteristics.
