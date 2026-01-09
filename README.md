
# Credit Risk Scoring Project

## 1. Project Overview
This project aims to build a robust **Credit Risk Scoring Model** using the **German Credit Data** dataset. The goal is to accurately classify loan applicants as either **Good (0)** or **Bad (1)** credit risks regarding their likelihood of repayment.

Achieving a high **Area Under the Curve (AUC)** score is critical in this domain, as it represents the model's ability to distinguish between high-risk and low-risk applicants effectively, minimizing financial losses while maximizing lending opportunities.

**Current Performance:**
- **ROC AUC Score**: **0.8348**
- **Methodology**: Weighted Soft-Voting Ensemble (XGBoost + Gradient Boosting + Random Forest + AdaBoost)

---

## 2. Dataset
The project uses the 'German Credit Data' from the UCI Machine Learning Repository.
*   **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data)
*   **Instances**: 1000
*   **Attributes**: 20 (7 numerical, 13 categorical)
*   **Target**: `label` (1 = Good, 2 = Bad). *Note: Remapped to 0=Good, 1=Bad for standard binary classification.*

## 3. Methodology & Implementation

### 3.1 Advanced Feature Engineering
To improve model performance beyond standard baselines, we engineered several new features to capture non-linear relationships and repayment burdens:

*   **Log Transformations**: Applied to skewed distributions (`amount`, `age`, `duration`) to normalize data for linear components of the ensemble.
*   **Credit Load**: A ratio feature representing the monthly financial burden.

```python
# Feature Engineering Snippet
df['log_amount'] = np.log1p(df['amount'])
df['log_age'] = np.log1p(df['age'])
df['log_duration'] = np.log1p(df['duration'])
df['credit_load'] = df['amount'] / df['duration']
```

### 3.2 preprocessing Pipeline
We used a `ColumnTransformer` to handle mixed data types cleanly, preventing data leakage:
*   **Numerical Data**: Imputed with median values and standardized using `StandardScaler`.
*   **Categorical Data**: Imputed with constant values and encoded using `OneHotEncoder`.

```python
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])
```

### 3.3 Model Architecture: Voting Ensemble
Instead of relying on a single algorithm, we constructed a **Soft Voting Classifier**. This ensemble combines the strengths of multiple powerful algorithms to reduce variance and improve generalization.

**Components:**
1.  **XGBoost (Weight: 2)**: State-of-the-art gradient boosting, tuned for AUC.
2.  **GradientBoostingClassifier (Weight: 2)**: Standard sklearn boosting, adds stability.
3.  **RandomForestClassifier (Weight: 1)**: Bagging approach, helps prevent overfitting.
4.  **AdaBoostClassifier (Weight: 1)**: Focuses on hard-to-classify examples.

```python
# Ensemble Definition
gb_clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
rf_clf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)
xgb_clf = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, eval_metric='auc', use_label_encoder=False, random_state=42)
ada_clf = AdaBoostClassifier(n_estimators=100, learning_rate=0.05, random_state=42)

ensemble_clf = VotingClassifier(
    estimators=[
        ('gb', gb_clf),
        ('rf', rf_clf),
        ('xgb', xgb_clf),
        ('ada', ada_clf)
    ],
    voting='soft', 
    weights=[2, 1, 2, 1] 
)
```

## 4. Performance Report

The model was evaluated using a stratified train-test split to ensure class distribution remains consistent.

### Final Metrics
| Metric | Value |
| :--- | :--- |
| **ROC AUC** | **0.835** |
| **Precision (Good - 0)** | **0.84** |
| **Recall (Good - 0)** | **0.91** |
| **F1-Score (Weighted)** | **0.82** |

### Interpretation
*   **AUC 0.835**: The model has a high probability (83.5%) of correctly ranking a randomly chosen 'Bad' credit applicant higher than a 'Good' one.
*   **Recall (0.91)**: The model is extremely effective at identifying safe borrowers, missing only ~9% of good candidates.
*   **Robustness**: The use of an ensemble ensures that the model is less likely to overfit to anomalies in the training data compared to a single Decision Tree or Neural Network.

## 5. How to Run
1.  Ensure you have the dependencies installed:
    ```bash
    pip install pandas numpy scikit-learn xgboost seaborn matplotlib
    ```
2.  Run the notebook:
    ```bash
    jupyter notebook scoreboard.ipynb
    ```
