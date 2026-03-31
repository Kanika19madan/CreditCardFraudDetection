# CreditCardFraudDetection

End-to-end Machine Learning project to detect fraudulent credit card transactions using anomaly detection techniques.

---

# Project Setup

### Create Virtual Environment

```
python -m venv venv
```

Activate environment

```
venv\Scripts\activate
```

---

# Install Dependencies

Install all required libraries:

```
pip install -r requirements.txt
```

This installs:

* pandas
* numpy
* scikit-learn
* matplotlib
* seaborn
* shap
* streamlit
* fastapi
* uvicorn
* joblib

---

# Project Structure

```
CreditCardFraudDetection
│
├── data
│   └── creditcard.csv
│
├── notebooks
│   └── EDA.ipynb
│
├── src
│   ├── train_isolation_forest.py
│   ├── train_lof.py
│   └── dataProcessing.py
│
├── models
│   └── isolation_forest.pkl
│
├── app
│   └── streamlit_app.py
│
├── requirements.txt
└── README.md
```

---

# Running the Project

Train the main model:

```
python src/train_isolation_forest.py
```

Train comparison model:

```
python src/train_lof.py
```

---

# Running the Dashboard

Launch the fraud detection dashboard:

```
streamlit run app/streamlit_app.py
```

This will open a browser interface where users can test fraud predictions.

---

# Git Workflow

Push changes to GitHub:

```
git add .
git commit -m "changes are made by Kanika"
git push
```

Example commit for this project:

```
git commit -m "Implemented fraud detection models and dashboard"
```

---

# Algorithms Used

## Isolation Forest

Isolation Forest detects anomalies by isolating data points using random trees.

Key parameters:

| Parameter     | Meaning                          |
| ------------- | -------------------------------- |
| n_estimators  | Number of trees                  |
| contamination | Expected proportion of anomalies |

Advantages:

* Fast on large datasets
* Scales well
* Can be saved and deployed
* Suitable for production systems

Output:
      precision    recall  f1-score   support
0       1.00      1.00      1.00     56864
1       0.33      0.34      0.33        98

              precision    recall  f1-score   support
    accuracy                           1.00     56962
   macro avg       0.66      0.67      0.67     56962
weighted avg       1.00      1.00      1.00     56962
---

## Local Outlier Factor (LOF)

LOF detects anomalies by comparing the local density of points with their neighbors.

Challenges:

* Compares each point with many neighbors
* Computational complexity ≈ O(n²)
* Slow for large datasets

Because of this, LOF is usually trained on a **subset of data**.

Output:
      precision    recall  f1-score   support
 0       1.00      1.00      1.00    284315
 1       0.05      0.05      0.05       492

                precision    recall  f1-score   support
accuracy                               1.00    284807
macro avg          0.52      0.52      0.52    284807
weighted avg       1.00      1.00      1.00    284807

---

# Difference Between Algorithms

| Isolation Forest | LOF                     |
| ---------------- | ----------------------- |
| Tree-based model | Density-based model     |
| Scales well      | Slow for large datasets |
| Easy to deploy   | Harder to deploy        |
| Can be saved     | Difficult to reuse      |

Therefore:

Isolation Forest → used for production
LOF → used for comparison / research

---

# Dataset

Credit Card Fraud Detection Dataset

* 284,807 transactions
* 492 fraud cases
* Highly imbalanced dataset

Fraud label:

```
0 → Normal transaction
1 → Fraud transaction
```

---

# Future Improvements

* Feature scaling pipeline
* Hyperparameter tuning
* SHAP explainability
* Fraud probability scoring
* API deployment using FastAPI
