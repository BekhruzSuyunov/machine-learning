# Customer churn

Which telecom customers are likely to leave? The data covers 7,043 customers, from the public [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset.

**What is inside**

- One scikit-learn pipeline that fills missing values, scales numbers, encodes text columns and trains the model
- A k-nearest neighbours model, checked with 5-fold cross-validation
- Accuracy, precision, recall and F1, plus a confusion matrix

**Result**

On the 1,409 customers kept for testing, the model finds about half of those who left (189 of 374).

Code: [main.ipynb](main.ipynb).
