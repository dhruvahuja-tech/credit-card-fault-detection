# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using classification models, built as a portfolio project demonstrating an end-to-end data science workflow — from raw data to a deployment-ready model.

---

## Business Problem

Credit card fraud costs financial institutions and customers billions of dollars annually. For a bank or payment processor, every transaction sits at the intersection of two competing risks:

- **Missing a fraud (False Negative):** Direct financial loss, potential regulatory exposure, and erosion of customer trust if a customer's card is compromised and the fraud goes undetected.
- **Wrongly flagging a genuine transaction (False Positive):** Customer friction — blocked payments, declined purchases, and support calls. Too many false alarms also overwhelm fraud-review teams, making the system operationally expensive and slower to catch real fraud.

This project frames fraud detection not just as a classification task, but as a **cost-sensitive business decision**: the right model isn't necessarily the one with the highest accuracy, but the one that balances catching fraud against the operational cost of false alarms — a trade-off explored explicitly throughout this project via Precision, Recall, F1-Score, and threshold tuning.

---

## Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection (MLG-ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Rows:** 284,807 transactions
- **Columns:** 31 (`Time`, `Amount`, `V1`–`V28` PCA-anonymized features, `Class`)
- **Target:** `Class` — 0 = Not Fraud, 1 = Fraud
- **Class Imbalance:** Fraud cases make up only ~0.17% of all transactions — this imbalance is the central challenge of the project and shapes nearly every modeling decision made.

---

## Project Workflow

1. **Data Loading & Exploration** — shape, data types, missing values, class distribution
2. **Exploratory Data Analysis (EDA)** — fraud vs non-fraud distribution, Amount/Time patterns, correlation analysis
3. **Preprocessing** — scaling `Amount` and `Time` with `StandardScaler`
4. **PCA Visualization** — 2D projection to visually inspect class separability
5. **Class Imbalance Handling** — SMOTE oversampling applied to training data only (never on test data, to avoid data leakage and preserve real-world evaluation)
6. **Baseline Model — Logistic Regression** — simple, interpretable benchmark
7. **Random Forest Classifier** — non-linear ensemble model
8. **XGBoost Classifier (Main Model)** — gradient boosting with hyperparameter tuning via `RandomizedSearchCV`
9. **Model Comparison** — ROC-AUC, Precision, Recall, F1-Score, and Confusion Matrix compared across all three models

**Key methodology note:** Train-test split was always performed *before* scaling and SMOTE, with SMOTE applied only to the training set — this prevents data leakage and ensures the test set reflects the real-world class imbalance a deployed model would face.

---

## Results Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9741 | 0.0578 | 0.9184 | 0.1088 | 0.9708 |
| Random Forest | 0.9994 | 0.8265 | 0.8265 | 0.8265 | 0.9644 |
| **XGBoost (Tuned)** | **0.9994** | **0.8235** | **0.8571** | **0.8400** | **0.9892** |

**Selected model: XGBoost**, with an F1-Score of 0.84 and ROC-AUC of 0.989 — the best balance of catching fraud (Recall) and minimizing false alarms (Precision) among all three models tested.

---

## Business Interpretation of Results

- **Why Logistic Regression was rejected despite 91.8% Recall:** Its Precision of just 5.8% means only ~1 in 17 transactions it flagged as fraud were actually fraudulent. In a real deployment, this would flood a fraud-review team with false alarms, making the system operationally unusable despite catching most real fraud.
- **Why XGBoost was selected:** It catches 85.7% of actual fraud cases while keeping roughly 82% of its fraud flags accurate — a practical, deployable balance between fraud prevention and customer experience.
- **Threshold tuning was explored** as an additional lever: since the classification threshold (default 0.5) is a business choice, not a fixed rule, it can be adjusted based on whether the organization prioritizes catching more fraud (lower threshold) or reducing false alarms (higher threshold).

---

## Tech Stack

- **Language:** Python
- **Core Libraries:** pandas, numpy, scikit-learn, imbalanced-learn (SMOTE), XGBoost
- **Visualization:** matplotlib, seaborn
- **Environment:** Jupyter Notebook

---

## Repository Structure

```
├── Data Loading And Data Understanding.ipynb
├── Modelling Using Logistic Regression.ipynb
├── Modelling Using RandomForest And XGBoost.ipynb
├── interview_qna_log.md
└── README.md
```

---

## Key Learnings & Talking Points

- Handling severe class imbalance (0.17% fraud rate) using SMOTE, applied correctly to avoid data leakage
- Understanding why Accuracy is a misleading metric for imbalanced classification
- The Precision-Recall trade-off and how it translates into real business costs
- Why tree-based models (Random Forest, XGBoost) don't require feature scaling or skew correction, unlike Logistic Regression
- Hyperparameter tuning using `RandomizedSearchCV` for computational efficiency
- Model selection based on business-relevant metrics (F1, ROC-AUC) rather than Accuracy alone

---

## Future Improvements

- Expand hyperparameter search space for XGBoost (e.g., `gamma`, `min_child_weight`, regularization terms)
- Compare `scale_pos_weight` (XGBoost's native imbalance handling) against SMOTE
- Deploy the final model via a Streamlit app for interactive fraud-risk scoring
- Incorporate cost-sensitive learning, assigning explicit monetary costs to false positives vs false negatives

---

## Author

**Dhruv Ahuja**
GitHub: [dhruvahuja-tech](https://github.com/dhruvahuja-tech)
LinkedIn: [linkedin.com/in/dhruv-ahuja-0b298a297](https://linkedin.com/in/dhruv-ahuja-0b298a297)
